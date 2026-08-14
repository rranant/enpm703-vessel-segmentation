"""
Evaluation metrics for retinal vessel segmentation.

ALL metrics are computed inside the FOV mask only. This is not cosmetic: an
all-background predictor scores 87.5% accuracy inside the FOV but 91.4% over the
full frame, because the black border outside the FOV is free correct background.

Both the training loop and the analysis notebook must import from THIS file, so
the two never drift apart in how they threshold or mask.
"""

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


# ---------------------------------------------------------------- helpers
def erode_fov(fov, erosion_px=4):
    """Shrink the FOV inward. Removes the bright FOV rim and the ~200 annotated
    vessel pixels that sit just outside the provided mask."""
    if erosion_px <= 0:
        return fov.astype(bool)
    k = np.ones((erosion_px * 2 + 1, erosion_px * 2 + 1), np.uint8)
    return ndimage.binary_erosion(fov.astype(bool), structure=k.astype(bool))


def binarize(prob, threshold=0.5):
    """Model output (float probabilities) -> boolean mask."""
    return np.asarray(prob) > threshold


# ---------------------------------------------------------------- core metrics
def dice(pred, target, fov=None):
    """2|A∩B| / (|A|+|B|). No true-negative term, so less border-inflated than
    accuracy, but still computed inside the FOV for consistency."""
    pred, target = _mask(pred, target, fov)
    denom = pred.sum() + target.sum()
    return 2.0 * (pred & target).sum() / denom if denom else 1.0


def iou(pred, target, fov=None):
    """|A∩B| / |A∪B| (Jaccard)."""
    pred, target = _mask(pred, target, fov)
    union = (pred | target).sum()
    return (pred & target).sum() / union if union else 1.0


def cl_dice(pred, target, fov=None):
    """Hard centerline Dice. Evaluation-time counterpart of the soft clDice used
    in the loss: skeletonize both masks and measure centerline agreement.
    Sensitive to breaks that Dice cannot see."""
    pred, target = _mask(pred, target, fov)
    if not pred.any() or not target.any():
        return 0.0
    sp, sg = skeletonize(pred), skeletonize(target)
    tprec = (sp & target).sum() / sp.sum() if sp.sum() else 0.0
    tsens = (sg & pred).sum() / sg.sum() if sg.sum() else 0.0
    return 2 * tprec * tsens / (tprec + tsens) if (tprec + tsens) else 0.0


def accuracy(pred, target, fov=None):
    """Included only to demonstrate border inflation. Do NOT report as headline."""
    p = np.asarray(pred, bool)
    t = np.asarray(target, bool)
    if fov is not None:
        f = np.asarray(fov, bool)
        n = f.sum()
        return ((p == t) & f).sum() / n if n else 0.0
    return (p == t).sum() / t.size


def sensitivity(pred, target, fov=None):
    """Recall: fraction of true vessel pixels recovered."""
    pred, target = _mask(pred, target, fov)
    return (pred & target).sum() / target.sum() if target.sum() else float("nan")


def specificity(pred, target, fov=None):
    pred, target = _mask(pred, target, fov)
    neg = ~target
    if fov is not None:
        neg = neg & np.asarray(fov, bool)
    return (~pred & neg).sum() / neg.sum() if neg.sum() else float("nan")


def n_components(pred, fov=None):
    """Betti-0 proxy: how many disconnected pieces the prediction is in."""
    pred, _ = _mask(pred, pred, fov)
    return int(ndimage.label(pred)[1])


def _mask(pred, target, fov):
    pred = np.asarray(pred, bool)
    target = np.asarray(target, bool)
    if fov is not None:
        f = np.asarray(fov, bool)
        pred, target = pred & f, target & f
    return pred, target


# ---------------------------------------------------------------- bundle
def all_metrics(prob, target, fov, threshold=0.5, erosion_px=4):
    """Every metric for one image, computed inside the eroded FOV.

    prob   : model output, float array in [0,1] (or an already-boolean mask)
    target : ground-truth mask
    fov    : raw FOV mask (eroded internally)
    """
    f = erode_fov(fov, erosion_px)
    pred = binarize(prob, threshold) if np.asarray(prob).dtype != bool else np.asarray(prob)
    return {
        "dice": dice(pred, target, f),
        "iou": iou(pred, target, f),
        "cldice": cl_dice(pred, target, f),
        "sensitivity": sensitivity(pred, target, f),
        "specificity": specificity(pred, target, f),
        "accuracy": accuracy(pred, target, f),
        "n_components": n_components(pred, f),
        "n_components_gt": n_components(np.asarray(target, bool), f),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    H, W = 200, 200
    yy, xx = np.mgrid[0:H, 0:W]
    fov = ((xx - 100) ** 2 + (yy - 100) ** 2) < 90 ** 2

    gt = np.zeros((H, W), bool)
    gt[95:100, 20:180] = True
    gt[40:160, 98:101] = True

    print("perfect prediction:")
    for k, v in all_metrics(gt.astype(float), gt, fov).items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\nall-background prediction (shows border inflation):")
    empty = np.zeros((H, W), bool)
    f = erode_fov(fov)
    print(f"  accuracy inside FOV : {accuracy(empty, gt, f):.4f}")
    print(f"  accuracy full frame : {(empty == gt).sum() / gt.size:.4f}")
    print("  ^ same useless model, better-looking number off the raw frame")
