"""
Loss functions. Based on Ramya's loss.py with the two review fixes applied:

  1. FIXED: the Dice term is no longer reweighted across alpha. The original
     BCE + (1-a)*softDice + a*softclDice shrank the Dice term as alpha rose, so
     the baseline and modified arms differed in TWO ways instead of one, which
     breaks the "only alpha varies" property the whole comparison rests on.
     Now BCE and Dice stay at fixed weight and alpha scales ONLY clDice.

  2. FIXED: BCE numerical stability. Predictions are clamped away from exactly
     0 and 1 before the log, so the loss cannot go to -inf/NaN as training
     sharpens or under mixed precision.

The anisotropic soft_erode (min of a 3x1 and a 1x3 erosion) is Ramya's and is
kept deliberately: it protects thin vessels from being erased during
skeletonization, which matters for our thin-vessel argument.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-7


# ---------------------------------------------------------------- soft skeleton
def soft_erode(img):
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skeletonize(img, iterations):
    """Iterative morphological thinning. `iterations` must be >= the maximum
    vessel radius for the skeleton to be fully extracted; our measured max on
    DRIVE is 9.2px, hence the default of 10 in ConnectivityLoss."""
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iterations):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


# ---------------------------------------------------------------- components
def soft_dice_loss(pred, target, smooth=1.0):
    dims = tuple(range(1, pred.dim()))
    inter = (pred * target).sum(dim=dims)
    d = (2.0 * inter + smooth) / (pred.sum(dim=dims) + target.sum(dim=dims) + smooth)
    return 1.0 - d.mean()


def soft_cldice_loss(pred, target, iterations, smooth=1.0):
    dims = tuple(range(1, pred.dim()))
    sp = soft_skeletonize(pred, iterations)
    st = soft_skeletonize(target, iterations)
    tprec = ((sp * target).sum(dim=dims) + smooth) / (sp.sum(dim=dims) + smooth)
    tsens = ((st * pred).sum(dim=dims) + smooth) / (st.sum(dim=dims) + smooth)
    cl = 2.0 * (tprec * tsens) / (tprec + tsens + smooth)
    return 1.0 - cl.mean()


class ConnectivityLoss(nn.Module):
    """L(alpha) = BCE + softDice + alpha * softclDice

    alpha = 0   -> baseline arm (BCE + soft Dice), clDice not computed at all
    alpha > 0   -> connectivity arm; the overlap terms are UNCHANGED, so alpha
                   is the only quantity that differs between arms.
    """

    def __init__(self, alpha=0.0, skeleton_iterations=10):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = alpha
        self.skeleton_iterations = skeleton_iterations

    def forward(self, pred, target):
        p = pred.clamp(EPS, 1.0 - EPS)          # fix 2: BCE stability
        loss = F.binary_cross_entropy(p, target) + soft_dice_loss(pred, target)
        if self.alpha > 0:                       # fix 1: overlap terms unscaled
            loss = loss + self.alpha * soft_cldice_loss(
                pred, target, self.skeleton_iterations)
        return loss


if __name__ == "__main__":
    torch.manual_seed(0)
    pred = torch.rand(2, 1, 48, 48, requires_grad=True)
    target = (torch.rand(2, 1, 48, 48) > 0.9).float()

    print("alpha sweep (overlap terms must stay constant):")
    base_overlap = (F.binary_cross_entropy(pred.clamp(EPS, 1 - EPS), target)
                    + soft_dice_loss(pred, target)).item()
    for a in (0.0, 0.1, 0.3, 0.5):
        total = ConnectivityLoss(alpha=a)(pred, target).item()
        print(f"  alpha={a}: total={total:.4f}  overlap part={base_overlap:.4f}  "
              f"clDice contribution={total - base_overlap:.4f}")

    print("\nalpha=0 exactly equals BCE + Dice computed independently:")
    a0 = ConnectivityLoss(alpha=0.0)(pred, target)
    manual = F.binary_cross_entropy(pred.clamp(EPS, 1 - EPS), target) + soft_dice_loss(pred, target)
    print(f"  match: {torch.allclose(a0, manual, atol=1e-6)}")

    print("\ngradients reach the prediction:")
    p2 = torch.rand(2, 1, 48, 48, requires_grad=True)
    ConnectivityLoss(alpha=0.3)(p2, target).backward()
    print(f"  ok: {p2.grad is not None and torch.isfinite(p2.grad).all().item()}")

    print("\nBCE stability at exact 0/1 predictions:")
    hard = torch.cat([torch.zeros(1, 1, 4, 4), torch.ones(1, 1, 4, 4)], 0)
    tgt = torch.cat([torch.zeros(1, 1, 4, 4), torch.ones(1, 1, 4, 4)], 0)
    v = ConnectivityLoss(alpha=0.0)(hard, tgt)
    print(f"  loss={v.item():.4f}  finite={torch.isfinite(v).item()}")
