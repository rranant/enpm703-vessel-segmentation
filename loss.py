import torch
import torch.nn as nn
import torch.nn.functional as F


# spft skeletonization :shit et al. 2021, Algorithm 1

def soft_erode(img):
    """anisotropic soft erosion.  min of horiz strip and + vert strip erosion.
    this keeps thin vessels from being erased"""
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def soft_open(img):
    """erode then dilate . removes anything too thin """
    return soft_dilate(soft_erode(img))


def soft_skeletonize(img, iterations):
    """
    peel the shape down, @ each layer, whatever the what's removed
    is the layers ridge (part of skeleton). prev ridges not readded, hence
    `skel * delta`.
    """
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iterations):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


# loss components

def soft_dice_loss(pred, target, smooth=1.0):
    """1 - soft Dice coefficient over (c, h, w) dims averaged over the batch."""
    dims = tuple(range(1, pred.dim()))
    intersection = (pred * target).sum(dim=dims)
    dice = (2.0 * intersection + smooth) / (pred.sum(dim=dims) + target.sum(dim=dims) + smooth)
    return 1.0 - dice.mean()


def soft_cldice_loss(pred, target, iterations, smooth=1.0):
    """1 - soft clDice. needs the skeleton of prediction AND ground truth"""
    dims = tuple(range(1, pred.dim()))
    skel_pred = soft_skeletonize(pred, iterations)
    skel_target = soft_skeletonize(target, iterations)

    tprec = (torch.sum(skel_pred * target, dim=dims) + smooth) / (torch.sum(skel_pred, dim=dims) + smooth)
    tsens = (torch.sum(skel_target * pred, dim=dims) + smooth) / (torch.sum(skel_target, dim=dims) + smooth)

    cl_dice = 2.0 * (tprec * tsens) / (tprec + tsens + 1e-8)
    return 1.0 - cl_dice.mean()


class ConnectivityLoss(nn.Module):
    """
    L(alpha) = BCE + (1 - alpha)*(1 - softDice) + alpha*(1 - softclDice)

    set alpha=0 for baseline arm. alpha in {0.1, ..., 0.5} for
    modified arm. @ alpha=0 the clDice term is skipped
    """

    def __init__(self, alpha=0.0, skeleton_iterations=10):
        super().__init__()
        if not 0.0 <= alpha <= 0.5:
            raise ValueError(f"alpha defined over [0, 0.5], got {alpha}")
        self.alpha = alpha
        self.skeleton_iterations = skeleton_iterations
        self.bce = nn.BCELoss()

    def forward(self, pred, target):
        loss = self.bce(pred, target) + (1 - self.alpha) * soft_dice_loss(pred, target)
        if self.alpha > 0:
            loss = loss + self.alpha * soft_cldice_loss(pred, target, self.skeleton_iterations)
        return loss


if __name__ == "__main__":
    torch.manual_seed(0)

    # --- 1.  shape/finiteness check, matching output shape 
    pred = torch.rand(2, 1, 48, 48, requires_grad=True)
    target = (torch.rand(2, 1, 48, 48) > 0.9).float()  # sparse, like real vessel labels

    for a in (0.0, 0.1, 0.5):
        loss = ConnectivityLoss(alpha=a)(pred, target)
        print(f"alpha={a}: loss={loss.item():.4f}, finite={torch.isfinite(loss).item()}")
    print()

    # --- 2. gradient flow: does backward() reach prediction
    pred2 = torch.rand(2, 1, 48, 48, requires_grad=True)
    loss2 = ConnectivityLoss(alpha=0.3)(pred2, target)
    loss2.backward()
    grad_ok = pred2.grad is not None and torch.isfinite(pred2.grad).all() and pred2.grad.abs().sum() > 0
    print(f"grads reach the prediction: {grad_ok}")
    print()

    # --- 3. alpha=0 recovers BCE + Dice, no clDice leakage
    baseline_loss = ConnectivityLoss(alpha=0.0)(pred, target)
    manual_bce_dice = nn.BCELoss()(pred, target) + soft_dice_loss(pred, target)
    match = torch.allclose(baseline_loss, manual_bce_dice, atol=1e-6)
    print(f"alpha=0  matches BCE+Dice computed independently: {match}")
    print()

    # --- 4. skeleton check
    thick_line = torch.zeros(1, 1, 48, 48)
    thick_line[0, 0, 20:26, 5:43] = 1.0  # a 6px-wide horizontal band
    skeleton = soft_skeletonize(thick_line, iterations=10)
    print(f"thick band pixel count:  {thick_line.sum().item():.0f}")
    print(f"skeleton pixel mass:     {skeleton.sum().item():.1f} (should be smaller)")
    inside_original = (skeleton * thick_line).sum().item()
    print(f"skeleton mass inside og shape: {inside_original:.1f} of {skeleton.sum().item():.1f} total")
    print()

    # --- 5. perfect match should score near loss minimum
    perfect_target = thick_line.clone()
    near_zero_loss = ConnectivityLoss(alpha=0.5, skeleton_iterations=10)(perfect_target, perfect_target)
    print(f"loss when prediction == target: {near_zero_loss.item():.4f} (should be small)")

    assert all([grad_ok, match]), "correctness check failed."
    print("\nChecks passed.")