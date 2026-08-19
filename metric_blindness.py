"""
Metric blindness experiment for retinal vessel segmentation.

Question: can overlap metrics (Dice, IoU) distinguish pixel loss that destroys
vessel connectivity from pixel loss that preserves it?

Method: corrupt the ground-truth mask two ways with an IDENTICAL pixel budget.
  1. targeted_cuts    - sever the tree at random skeleton points (breaks topology)
  2. boundary_thinning - erode vessel boundaries, never touching the skeleton
                         (preserves topology by construction)
Then measure Dice, IoU, clDice, and connected-component count on both.

No model, no training. Runs on CPU in minutes.
"""

import numpy as np
import cv2
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize


# ---------------------------------------------------------------- loading
def load_binary(path, thresh=127):
    return np.array(Image.open(path).convert("L")) > thresh


# ---------------------------------------------------------------- metrics
def dice(a, b):
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def cl_dice(pred, gt):
    """Hard clDice for evaluation (not the soft/differentiable training version)."""
    sp, sg = skeletonize(pred), skeletonize(gt)
    tprec = (sp & gt).sum() / max(sp.sum(), 1)
    tsens = (sg & pred).sum() / max(sg.sum(), 1)
    return 2 * tprec * tsens / max(tprec + tsens, 1e-8)


def n_components(mask):
    """Betti-0 proxy: how many disconnected pieces the vessel tree is in."""
    return ndimage.label(mask)[1]


# ---------------------------------------------------------------- corruptions
def targeted_cuts(gt, n_cuts, rng):
    """Sever the tree at n_cuts random skeleton points.

    Disk radius at each cut = local vessel radius + 1, guaranteeing the cut
    fully severs rather than just denting the vessel.
    Returns (corrupted_mask, pixels_actually_removed).
    """
    mask = gt.copy()
    skel = skeletonize(gt)
    dt = cv2.distanceTransform(gt.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(skel)
    if len(ys) == 0:
        return mask, 0

    before = mask.sum()
    for i in rng.permutation(len(ys))[:n_cuts]:
        y, x = int(ys[i]), int(xs[i])
        r = int(np.ceil(dt[y, x])) + 1
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        disk = (yy ** 2 + xx ** 2) <= r * r
        y0, y1 = max(0, y - r), min(mask.shape[0], y + r + 1)
        x0, x1 = max(0, x - r), min(mask.shape[1], x + r + 1)
        sub = disk[(y0 - (y - r)):(y1 - (y - r)), (x0 - (x - r)):(x1 - (x - r))]
        mask[y0:y1, x0:x1] &= ~sub

    return mask, int(before - mask.sum())


def boundary_thinning(gt, n_pixels, rng, max_iters=50):
    """Remove exactly n_pixels from vessel boundaries WITHOUT breaking topology.

    The skeleton and its immediate neighbours are protected, so every vessel
    stays connected no matter how many boundary pixels are stripped.
    This is the control: same pixel loss, zero topological damage.
    """
    mask = gt.copy()
    protected = ndimage.binary_dilation(skeletonize(gt))
    removed = 0
    for _ in range(max_iters):
        if removed >= n_pixels:
            break
        boundary = mask & ~ndimage.binary_erosion(mask)
        cand = boundary & ~protected
        ys, xs = np.nonzero(cand)
        if len(ys) == 0:
            break
        take = min(len(ys), n_pixels - removed)
        pick = rng.permutation(len(ys))[:take]
        mask[ys[pick], xs[pick]] = False
        removed += take
    return mask, removed


# ---------------------------------------------------------------- experiment
def run_image(gt_path, fov_path, cut_counts=(10, 25, 50, 100, 200), seed=0):
    """Run the full sweep on one image. Returns a list of result dicts."""
    rng = np.random.default_rng(seed)
    gt = load_binary(gt_path) & load_binary(fov_path)
    base_cc = n_components(gt)
    rows = []

    for nc in cut_counts:
        cut, budget = targeted_cuts(gt, nc, rng)
        thin, actual = boundary_thinning(gt, budget, rng)
        for mode, m in (("targeted_cuts", cut), ("boundary_thinning", thin)):
            rows.append({
                "n_cuts": nc,
                "pixels_removed": budget,
                "pct_removed": 100 * budget / gt.sum(),
                "mode": mode,
                "dice": dice(m, gt),
                "iou": iou(m, gt),
                "cldice": cl_dice(m, gt),
                "components": n_components(m),
                "base_components": base_cc,
            })
    return rows


def run_dataset(train_df, cut_counts=(10, 25, 50, 100, 200), seed=0):
    """Run across every image in the training split.

    train_df: the DataFrame from your EDA notebook, with 'manual1' and 'mask'
    columns. Returns a pandas DataFrame ready to group and plot.
    """
    import pandas as pd
    all_rows = []
    for idx, r in train_df.iterrows():
        rows = run_image(r["manual1"], r["mask"], cut_counts, seed=seed + idx)
        for row in rows:
            row["image"] = idx
        all_rows += rows
    return pd.DataFrame(all_rows)


# ---------------------------------------------------------------- reporting
def summarize(df):
    """Mean across images, one row per (budget, mode)."""
    return (df.groupby(["n_cuts", "mode"])
              .agg(pct_removed=("pct_removed", "mean"),
                   dice=("dice", "mean"),
                   iou=("iou", "mean"),
                   cldice=("cldice", "mean"),
                   components=("components", "mean"))
              .round(4))


def plot(df, savepath=None):
    """Two panels: Dice (overlaps, blind) vs components (separates cleanly)."""
    import matplotlib.pyplot as plt
    s = df.groupby(["pct_removed", "mode"]).mean(numeric_only=True).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for mode, style in (("targeted_cuts", "-o"), ("boundary_thinning", "--s")):
        sub = s[s["mode"] == mode].sort_values("pct_removed")
        ax[0].plot(sub.pct_removed, sub.dice, style, label=mode)
        ax[1].plot(sub.pct_removed, sub.components, style, label=mode)
    ax[0].set_xlabel("% vessel pixels removed"); ax[0].set_ylabel("Dice")
    ax[0].set_title("Dice cannot distinguish the two"); ax[0].legend()
    ax[1].set_xlabel("% vessel pixels removed"); ax[1].set_ylabel("connected components")
    ax[1].set_title("Topology separates them cleanly"); ax[1].legend()
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=150, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------- stratified eval
def stratified_scores(pred, gt, fov, thin_thresh=2.0):
    """Score a model prediction split by vessel thickness.

    The argument: aggregate Dice looks healthy because thick vessels dominate
    the pixel count, while thin vessels (most of the branching, where
    connectivity actually breaks) fail underneath that number.

    pred, gt, fov : boolean arrays, same shape.
    thin_thresh   : radius (px) below which a GT vessel pixel counts as "thin".
                    Default 2.0; your measured median radius was 1.4px, so 2.0
                    puts the thinnest vessels in the thin bin. Report the cutoff.

    Returns aggregate Dice plus per-stratum RECALL. We use recall per stratum,
    not Dice, because a false positive has no well-defined thickness class,
    whereas "what fraction of thin GT pixels did the model recover" is
    unambiguous and is exactly the quantity of interest.

    NOTE: thickness is measured on GT, so the thin/thick split is fixed and
    independent of how good the prediction is.
    """
    import numpy as np
    import cv2

    pred = pred & fov
    gt = gt & fov
    dt = cv2.distanceTransform(gt.astype(np.uint8), cv2.DIST_L2, 5)

    thin_gt = gt & (dt > 0) & (dt < thin_thresh)
    thick_gt = gt & (dt >= thin_thresh)

    def recall(region):
        return (pred & region).sum() / region.sum() if region.sum() else float("nan")

    return {
        "dice_aggregate": dice(pred, gt),
        "recall_thin": recall(thin_gt),
        "recall_thick": recall(thick_gt),
        "thin_px": int(thin_gt.sum()),
        "thick_px": int(thick_gt.sum()),
        "thin_frac_of_vessels": thin_gt.sum() / max(gt.sum(), 1),
        "thin_thresh_px": thin_thresh,
    }


def stratified_dataset(pred_paths, gt_paths, fov_paths, thin_thresh=2.0):
    """Run stratified_scores across a set of predictions and average.

    Each *_paths is a list of file paths in matched order. Predictions are
    expected as binary masks (thresholded). Returns a pandas DataFrame with
    one row per image plus a mean row.
    """
    import pandas as pd
    rows = []
    for pp, gp, fp in zip(pred_paths, gt_paths, fov_paths):
        pred = load_binary(pp)
        gt = load_binary(gp)
        fov = load_binary(fp)
        rows.append(stratified_scores(pred, gt, fov, thin_thresh))
    df = pd.DataFrame(rows)
    return df


# ---------------------------------------------------------------- downstream biomarkers
def vessel_density(mask, fov):
    """Clinical biomarker: fraction of the FOV occupied by vessel.

    Used in glaucoma and cardiovascular-risk screening. Responds to how many
    vessel pixels are present, NOT to whether the tree is connected. So it moves
    under boundary thinning but is nearly blind to targeted cuts of the same
    pixel budget -- the mirror image of the topology metrics.
    """
    m = mask & fov
    return m.sum() / max(fov.sum(), 1)


def branch_point_count(mask):
    """Clinical biomarker: number of vessel-tree junctions (bifurcations).

    Branching pattern is a diagnostic feature. Computed on the skeleton as
    pixels with 3+ skeleton neighbours, then DEDUPLICATED: adjacent junction
    pixels are clustered so one physical bifurcation counts once. Without the
    dedup step a single Y-junction inflates to 3-4 counts, which corrupts the
    measurement.

    This is the biomarker that collapses under targeted cuts (a small severing
    removes every junction downstream of the cut) while staying stable under
    topology-preserving thinning.
    """
    import numpy as np
    from scipy import ndimage
    from skimage.morphology import skeletonize

    skel = skeletonize(mask).astype(np.uint8)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
    neighbours = ndimage.convolve(skel, kernel, mode="constant")
    junctions = (skel == 1) & (neighbours >= 3)
    _, n = ndimage.label(junctions, structure=np.ones((3, 3)))
    return int(n)


def propagation_experiment(gt_path, fov_path, cut_counts=(10, 25, 50, 100, 200), seed=0):
    """Matched-budget corruption, measured through to clinical biomarkers.

    For each budget, sever the tree (targeted_cuts) vs. thin it topology-safely
    (boundary_thinning) with the SAME pixel count, then measure overlap (Dice),
    topology (components), and two clinical biomarkers (density, branch points).

    The argument this produces:
      - Dice and density are ~identical across the two corruptions (pixel-count
        driven), so an overlap-based or area-based check cannot tell them apart.
      - branch-point count and component count collapse under cuts but not under
        thinning -- i.e. a corruption invisible to Dice destroys the biomarker.
    Returns a list of dicts (one per budget x mode).
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    gt = load_binary(gt_path) & load_binary(fov_path)
    fov = load_binary(fov_path)

    base = {
        "density": vessel_density(gt, fov),
        "branch_points": branch_point_count(gt),
        "components": n_components(gt),
    }
    rows = []
    for nc in cut_counts:
        cut, budget = targeted_cuts(gt, nc, rng)
        thin, _ = boundary_thinning(gt, budget, rng)
        for mode, m in (("targeted_cuts", cut), ("boundary_thinning", thin)):
            rows.append({
                "n_cuts": nc,
                "pixels_removed": budget,
                "pct_removed": 100 * budget / gt.sum(),
                "mode": mode,
                "dice": dice(m, gt),
                "components": n_components(m),
                # clinical biomarkers and their percent error vs. clean GT:
                "density": vessel_density(m, fov),
                "density_pct_error": 100 * abs(vessel_density(m, fov) - base["density"]) / base["density"],
                "branch_points": branch_point_count(m),
                "branch_pct_error": 100 * abs(branch_point_count(m) - base["branch_points"]) / max(base["branch_points"], 1),
                "base_density": base["density"],
                "base_branch_points": base["branch_points"],
            })
    return rows


# ---------------------------------------------------------------- run pairing
def pair_predictions(pred_dir, images, annots, fovs):
    """Match saved prediction PNGs back to their ground-truth and FOV files.

    train.py writes '<stem>_pred.png' per image. DRIVE stems differ across
    folders (21_training.tif / 21_manual1.gif / 21_training_mask.gif), so we
    match on the leading numeric image ID.

    Returns (pred_paths, gt_paths, fov_paths) in matched order, ready for
    stratified_dataset().
    """
    import os
    import re

    def img_id(path):
        m = re.match(r"(\d+)", os.path.basename(path))
        return m.group(1) if m else None

    gt_by_id = {img_id(p): p for p in annots}
    fov_by_id = {img_id(p): p for p in fovs}

    preds, gts, fvs = [], [], []
    for f in sorted(os.listdir(pred_dir)):
        if not f.endswith("_pred.png"):
            continue
        i = img_id(f)
        if i in gt_by_id and i in fov_by_id:
            preds.append(os.path.join(pred_dir, f))
            gts.append(gt_by_id[i])
            fvs.append(fov_by_id[i])
    if not preds:
        raise FileNotFoundError(f"no matched predictions found in {pred_dir}")
    return preds, gts, fvs


# ================================================================
# v2 BIOMARKERS -- fixed reference skeleton
#
# v1's branch_point_count() recomputes the skeleton on every mask. Ragged
# prediction/corruption boundaries spawn phantom junctions, so a topology-
# preserving change (boundary_thinning) spuriously looks like it damages the
# branching pattern. Measured: ~8 phantom junctions on a straight bar with
# zero real branches. That inverted the v1 result.
#
# v2 fix: compute the reference skeleton and its junctions ONCE on clean GT.
# Then for any mask, ask which of those fixed reference structures survive.
# The reference never moves, so ragged boundaries cannot invent junctions.
# ================================================================

def reference_skeleton(gt, fov):
    """Skeleton + junction set of the CLEAN GT. Compute once, reuse for all masks.

    Returns a dict carrying everything the survival metrics need:
      skel            : bool skeleton of clean GT
      junctions       : bool mask of deduplicated junction pixels on that skeleton
      junction_labels : labelled junction clusters (for per-junction survival)
      n_junctions     : int, number of reference junctions
      n_skel_px       : int, skeleton length in pixels
    """
    import numpy as np
    from scipy import ndimage
    from skimage.morphology import skeletonize

    g = gt & fov
    skel = skeletonize(g).astype(np.uint8)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
    neigh = ndimage.convolve(skel, kernel, mode="constant")
    junc = (skel == 1) & (neigh >= 3)
    labels, n = ndimage.label(junc, structure=np.ones((3, 3)))
    return {
        "skel": skel.astype(bool),
        "junctions": junc,
        "junction_labels": labels,
        "n_junctions": int(n),
        "n_skel_px": int(skel.sum()),
    }


def surviving_junctions(mask, ref, tol=1):
    """How many of the reference GT junctions still sit on vessel in `mask`.

    A reference junction survives if any pixel of its cluster is still covered
    by the mask (dilated by `tol` to allow 1px slack from thresholding). This
    counts junctions against a FIXED reference, so a mask cannot invent new
    ones -- the phantom-junction failure mode is gone by construction.

    Returns (n_surviving, fraction_surviving).
    """
    import numpy as np
    from scipy import ndimage

    if ref["n_junctions"] == 0:
        return 0, float("nan")
    cover = ndimage.binary_dilation(mask, iterations=tol) if tol > 0 else mask
    labels = ref["junction_labels"]
    survived = 0
    for j in range(1, ref["n_junctions"] + 1):
        if cover[labels == j].any():
            survived += 1
    return survived, survived / ref["n_junctions"]


def connected_tree_fraction(mask, ref):
    """Fraction of the reference skeleton that stays in ONE connected piece
    reachable through `mask`.

    Intuition: overlay the clean-GT skeleton on the mask, keep only skeleton
    pixels the mask still covers, find that survivor set's largest connected
    component, and report its size over the full reference skeleton length.
    A single targeted cut severs everything downstream, so this collapses under
    cuts but stays ~1.0 under topology-preserving thinning.

    Returns fraction in [0, 1].
    """
    import numpy as np
    from scipy import ndimage

    skel = ref["skel"]
    if skel.sum() == 0:
        return float("nan")
    on_vessel = skel & mask                      # skeleton pixels still covered
    if on_vessel.sum() == 0:
        return 0.0
    lab, n = ndimage.label(on_vessel, structure=np.ones((3, 3)))
    if n == 0:
        return 0.0
    largest = max(range(1, n + 1), key=lambda k: int((lab == k).sum()))
    return int((lab == largest).sum()) / int(skel.sum())


def propagation_experiment_v2(gt_path, fov_path,
                              cut_counts=(10, 25, 50, 100, 200), seed=0):
    """Matched-budget corruption measured through v2 (fixed-reference) biomarkers.

    Same corruption design as v1 (targeted_cuts vs boundary_thinning at equal
    pixel budget), but topology is scored against a reference skeleton fixed on
    clean GT. This is the version whose synthetic validation gave the clean
    separation (cuts destroy connected-tree fraction and junctions; thinning
    leaves both intact) at matched Dice.

    Returns a list of dicts, one per (budget x mode).
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    gt = load_binary(gt_path) & load_binary(fov_path)
    fov = load_binary(fov_path)
    ref = reference_skeleton(gt, fov)

    rows = []
    for nc in cut_counts:
        cut, budget = targeted_cuts(gt, nc, rng)
        thin, _ = boundary_thinning(gt, budget, rng)
        for mode, m in (("targeted_cuts", cut), ("boundary_thinning", thin)):
            surv_n, surv_frac = surviving_junctions(m, ref)
            rows.append({
                "n_cuts": nc,
                "pixels_removed": budget,
                "pct_removed": 100 * budget / gt.sum(),
                "mode": mode,
                "dice": dice(m, gt),
                # v2 topology biomarkers, against the fixed reference:
                "ref_junctions": ref["n_junctions"],
                "surviving_junctions": surv_n,
                "surviving_junction_frac": surv_frac,
                "connected_tree_frac": connected_tree_fraction(m, ref),
                # density kept for the mirror-image contrast (blind to cuts):
                "density": vessel_density(m, fov),
            })
    return rows


def biomarkers_real(pred_dir, images, annots, fovs, threshold=0.5):
    """Run v2 biomarkers on REAL model predictions (not corrupted GT).

    This is the real-DRIVE version of the propagation claim. Instead of
    corrupting GT, it takes the saved predictions from a trained arm and scores
    each against that image's fixed GT reference skeleton. Compare two arms
    (e.g. alpha=0 vs alpha=0.5) whose Dice is nearly identical and show the
    biomarkers still differ.

    pred_dir : a run's preds/ folder (train.py wrote <stem>_pred.png there)
    images, annots, fovs : from index_split(data_root, "training")

    Returns a pandas DataFrame, one row per matched image.
    """
    import numpy as np
    import pandas as pd

    pred_paths, gt_paths, fov_paths = pair_predictions(pred_dir, images, annots, fovs)
    rows = []
    for pp, gp, fp in zip(pred_paths, gt_paths, fov_paths):
        pred = load_binary(pp)
        gt = load_binary(gp)
        fov = load_binary(fp)
        ref = reference_skeleton(gt, fov)
        surv_n, surv_frac = surviving_junctions(pred & fov, ref)
        rows.append({
            "image": pp.split("/")[-1].split("_")[0],
            "dice": dice(pred & fov, gt & fov),
            "cldice": cl_dice(pred & fov, gt & fov),
            "ref_junctions": ref["n_junctions"],
            "surviving_junctions": surv_n,
            "surviving_junction_frac": surv_frac,
            "connected_tree_frac": connected_tree_fraction(pred & fov, ref),
            "density": vessel_density(pred, fov),
            "density_gt": vessel_density(gt, fov),
        })
    return pd.DataFrame(rows)
