"""
loocv_propagation.py  --  20-image biomarker propagation from LOOCV predictions.

Pairs the alpha=0 and alpha=0.5 LOOCV predictions fold-by-fold (same held-out
image, two models) and runs the v2 fixed-reference biomarkers on each. This is
the 20-image version of the propagation claim: two models Dice calls equivalent,
scored on connectivity biomarkers.

Requires the v2 metric_blindness.py (the one with reference_skeleton,
surviving_junctions, connected_tree_fraction). Run on CPU; no GPU needed.

Folder layout on Drive (confirm the exact depth once, then set PRED_SUBPATH):
    enpm703-runs/loocv/a0.0/hold{i}/.../preds/<stem>_pred.png
    enpm703-runs/loocv/a0.5/hold{i}/.../preds/<stem>_pred.png
train.py writes preds under out_root, but ALSO nests a run_name dir
(alpha{a}_seed{s}_hold{i}). So the real preds dir may be:
    a0.0/hold{i}/preds                         (if out_root won)
  or
    a0.0/hold{i}/alpha0.0_seed0_hold{i}/preds  (if run_name nested)
Set PRED_SUBPATH below to whichever matches. _find_preds() also auto-searches.
"""

import os
import glob
import numpy as np
import pandas as pd

import metric_blindness as mb
from dataset import index_split

DATA_ROOT = "/content/drive/MyDrive/DRIVE"
LOOCV_ROOT = "/content/drive/MyDrive/enpm703-runs/loocv"
N_FOLDS = 20


def _find_preds(arm_dir, held):
    """Locate the preds/ dir for one fold, tolerating the run_name nesting."""
    # search a couple of plausible depths for a preds dir with a _pred.png in it
    for pat in (f"hold{held:02d}/preds",
                f"hold{held:02d}/*/preds",
                f"hold{held:02d}/**/preds"):
        for cand in glob.glob(os.path.join(arm_dir, pat), recursive=True):
            if glob.glob(os.path.join(cand, "*_pred.png")):
                return cand
    raise FileNotFoundError(f"no preds dir for fold {held} under {arm_dir}")


def run(loocv_root=LOOCV_ROOT, data_root=DATA_ROOT,
        arm_a="a0.0", arm_b="a0.5"):
    images, annots, fovs = index_split(data_root, "training")
    rows_a, rows_b = [], []

    for held in range(N_FOLDS):
        pa = _find_preds(os.path.join(loocv_root, arm_a), held)
        pb = _find_preds(os.path.join(loocv_root, arm_b), held)
        # biomarkers_real matches predictions to GT by image id; each fold's
        # preds dir holds exactly the one held-out image.
        da = mb.biomarkers_real(pa, images, annots, fovs)
        db = mb.biomarkers_real(pb, images, annots, fovs)
        da["held_out"] = held
        db["held_out"] = held
        rows_a.append(da)
        rows_b.append(db)

    A = pd.concat(rows_a, ignore_index=True)
    B = pd.concat(rows_b, ignore_index=True)

    print(f"paired biomarker propagation over {len(A)} images "
          f"(alpha=0 vs alpha=0.5)\n")
    for col in ["dice", "cldice", "connected_tree_frac",
                "surviving_junction_frac"]:
        ma, mb_ = A[col].mean(), B[col].mean()
        # pair by held_out for a per-image mean difference
        merged = A[["held_out", col]].merge(
            B[["held_out", col]], on="held_out", suffixes=("_a", "_b"))
        d = merged[f"{col}_b"] - merged[f"{col}_a"]
        wins = int((d > 0).sum())
        print(f"[{col}]")
        print(f"  alpha=0     {ma:.4f}")
        print(f"  alpha=0.5   {mb_:.4f}")
        print(f"  mean diff   {d.mean():+.4f}   ({wins}/{len(d)} favor alpha=0.5)")
        print()

    A.to_csv(os.path.join(loocv_root, "biomarkers_a0.0.csv"), index=False)
    B.to_csv(os.path.join(loocv_root, "biomarkers_a0.5.csv"), index=False)
    print(f"saved per-image CSVs to {loocv_root}")
    return A, B


if __name__ == "__main__":
    run()
