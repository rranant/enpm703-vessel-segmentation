"""
Training + evaluation for the DRIVE baseline and the alpha sweep.

Designed so that a single call -- train(alpha=..., seed=...) -- is one arm of
the controlled comparison. Everything except alpha is held fixed:
architecture, seed, optimizer, LR schedule, augmentation, patch sampling,
batch size, epoch count.

Saves per-image binary prediction masks, not just scalar metrics. The
thickness-stratified analysis in metric_blindness.py needs the masks.
"""

import json
import os
import random
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import DrivePatches, index_split, load_binary, load_rgb, preprocess_image, erode_fov
from loss import ConnectivityLoss
from metrics import all_metrics
from unet import UNet


def set_seed(seed):
    """Every source of randomness, so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict_full_image(model, rgb, device, patch=48, stride=24):
    """Sliding-window inference over a whole image with overlap averaging.

    Averaging overlapping windows avoids the seam artifacts you get from
    tiling, which matter here because seams look like vessel breaks and would
    contaminate the connectivity metrics.
    """
    model.eval()
    img = preprocess_image(rgb)
    h, w = img.shape
    acc = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)

    ys = list(range(0, max(h - patch, 0) + 1, stride))
    xs = list(range(0, max(w - patch, 0) + 1, stride))
    if ys[-1] != h - patch:
        ys.append(h - patch)
    if xs[-1] != w - patch:
        xs.append(w - patch)

    for y in ys:
        for x in xs:
            tile = img[y:y + patch, x:x + patch]
            t = torch.from_numpy(tile).float()[None, None].to(device)
            out = model(t)[0, 0].cpu().numpy()
            acc[y:y + patch, x:x + patch] += out
            cnt[y:y + patch, x:x + patch] += 1.0

    return acc / np.maximum(cnt, 1e-8)


def evaluate(model, images, annots, fovs, device, out_dir=None, threshold=0.5):
    """Full-image evaluation inside the eroded FOV. Saves prediction masks."""
    rows = []
    for ip, ap, fp in zip(images, annots, fovs):
        rgb = load_rgb(ip)
        gt = load_binary(ap)
        fov = load_binary(fp)
        prob = predict_full_image(model, rgb, device)
        m = all_metrics(prob, gt, fov, threshold=threshold)
        m["image"] = os.path.basename(ip)
        rows.append(m)

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            stem = os.path.splitext(os.path.basename(ip))[0]
            pred = (prob > threshold) & erode_fov(fov)
            Image.fromarray((pred * 255).astype(np.uint8)).save(
                os.path.join(out_dir, f"{stem}_pred.png"))
            np.save(os.path.join(out_dir, f"{stem}_prob.npy"), prob.astype(np.float32))
    return rows


def train(data_root, alpha=0.0, seed=0, epochs=30, patches_per_epoch=2000,
          batch_size=32, lr=1e-3, patch_size=48, vessel_bias=0.5,
          skeleton_iterations=10, val_fraction=0.2, out_root="runs", device=None):
    """One arm of the comparison. Returns a dict of results."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    images, annots, fovs = index_split(data_root, "training")
    if not annots:
        raise RuntimeError("training split has no annotations")

    # Fixed split: same images in train/val for every arm, so alpha is the only
    # thing that varies. Derived from a constant seed, NOT the run seed.
    order = np.random.default_rng(12345).permutation(len(images))
    n_val = max(1, int(round(len(images) * val_fraction)))
    val_idx, tr_idx = order[:n_val], order[n_val:]

    tr = [[images[i] for i in tr_idx], [annots[i] for i in tr_idx], [fovs[i] for i in tr_idx]]
    va = [[images[i] for i in val_idx], [annots[i] for i in val_idx], [fovs[i] for i in val_idx]]

    ds = DrivePatches(*tr, patch_size=patch_size, patches_per_epoch=patches_per_epoch,
                      vessel_bias=vessel_bias, augment_data=True, seed=seed)
    # drop_last=True: BatchNorm errors on a final batch of size 1.
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True,
                    num_workers=2, pin_memory=(device == "cuda"))

    model = UNet(in_channels=1, out_channels=1).to(device)
    criterion = ConnectivityLoss(alpha=alpha, skeleton_iterations=skeleton_iterations)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    run_name = f"alpha{alpha}_seed{seed}"
    run_dir = os.path.join(out_root, run_name)
    os.makedirs(run_dir, exist_ok=True)

    history, best_dice, t0 = [], -1.0, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        ds.seed = seed * 1000 + ep      # fresh but deterministic patches each epoch
        total, nb = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            opt.step()
            total += loss.item()
            nb += 1
        sched.step()

        val_rows = evaluate(model, *va, device=device)
        val_dice = float(np.mean([r["dice"] for r in val_rows]))
        val_cldice = float(np.mean([r["cldice"] for r in val_rows]))
        history.append({"epoch": ep, "train_loss": total / max(nb, 1),
                        "val_dice": val_dice, "val_cldice": val_cldice})
        print(f"[{run_name}] epoch {ep:3d}  loss {total/max(nb,1):.4f}  "
              f"val Dice {val_dice:.4f}  val clDice {val_cldice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt")))
    final = evaluate(model, *va, device=device, out_dir=os.path.join(run_dir, "preds"))

    keys = [k for k in final[0] if k != "image"]
    summary = {
        "alpha": alpha, "seed": seed, "epochs": epochs,
        "n_train": len(tr[0]), "n_val": len(va[0]),
        "minutes": (time.time() - t0) / 60.0,
        "params": sum(p.numel() for p in model.parameters()),
        **{f"val_{k}": float(np.mean([r[k] for r in final])) for k in keys},
    }
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump({"summary": summary, "history": history, "per_image": final}, f, indent=2)

    print("\n" + json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/content/drive/MyDrive/DRIVE")
    p.add_argument("--alpha", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--out-root", default="runs")
    a = p.parse_args()
    train(a.data_root, alpha=a.alpha, seed=a.seed, epochs=a.epochs, out_root=a.out_root)
