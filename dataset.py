"""
DRIVE patch dataset.

Builds on Ramya's preprocessing.py, with two fixes from the code review:
  1. Vessel-biased patch sampling. Uniform sampling over the FOV yields ~20%
     entirely empty patches (vessels are only ~12.5% of FOV pixels), which
     wastes compute and biases the model toward predicting background -- the
     exact failure our thin-vessel analysis is trying to attribute to the metric.
  2. Seeded RNG threaded through everything, so runs are reproducible. No
     helper is allowed to fall back to an unseeded default.

Images load with PIL. The .gif annotations and FOV masks REQUIRE .convert("L"):
GIFs are palette-indexed, so without it you can read palette indices instead of
intensities.
"""

import glob
import os

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from torch.utils.data import Dataset


# ---------------------------------------------------------------- io
def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def load_binary(path, thresh=127):
    """.convert('L') is mandatory for the palette-indexed GIFs."""
    return np.array(Image.open(path).convert("L")) > thresh


def index_split(root, split):
    """Return (images, annotations, fov_masks) path lists. Annotations may be
    empty: our DRIVE mirror ships the test split without them."""
    d = os.path.join(root, split)

    def grab(*names):
        for n in names:
            hits = sorted(glob.glob(os.path.join(d, n, "*")))
            if hits:
                return hits
        return []

    images = grab("images", "image")
    annots = grab("1st_manual", "1st manual", "manual1", "labels")
    fovs = grab("mask", "masks")
    if not images:
        raise FileNotFoundError(f"no images under {d}")
    if len(fovs) != len(images):
        raise ValueError(f"{split}: {len(images)} images but {len(fovs)} FOV masks")
    if annots and len(annots) != len(images):
        raise ValueError(f"{split}: {len(images)} images but {len(annots)} annotations")
    return images, annots, fovs


# ---------------------------------------------------------------- preprocessing
def preprocess_image(rgb, clip_limit=2.0, tile_grid=(8, 8)):
    """Green channel (measured CNR 0.48 vs 0.24 blue, 0.12 red; best in 18/20
    images) -> CLAHE -> float32 in [0,1]."""
    green = rgb[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(green).astype(np.float32) / 255.0


def erode_fov(fov, erosion_px=4):
    k = np.ones((erosion_px * 2 + 1, erosion_px * 2 + 1), np.uint8)
    return cv2.erode(fov.astype(np.uint8), k, iterations=1).astype(bool)


# ---------------------------------------------------------------- augmentation
def elastic_deform(image, label, rng, alpha=8, sigma=3):
    """Same displacement field for both. order=1 for the image (smooth),
    order=0 for the label so it stays strictly binary."""
    shape = image.shape
    dx = gaussian_filter(rng.random(shape) * 2 - 1, sigma) * alpha
    dy = gaussian_filter(rng.random(shape) * 2 - 1, sigma) * alpha
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    idx = (y + dy).reshape(-1, 1), (x + dx).reshape(-1, 1)
    wi = map_coordinates(image, idx, order=1, mode="reflect").reshape(shape)
    wl = map_coordinates(label, idx, order=0, mode="reflect").reshape(shape)
    return wi, wl


def augment(image, label, rng, use_elastic=True):
    if rng.random() < 0.5:
        image, label = np.fliplr(image), np.fliplr(label)
    if rng.random() < 0.5:
        image, label = np.flipud(image), np.flipud(label)
    k = int(rng.integers(0, 4))
    image, label = np.rot90(image, k), np.rot90(label, k)
    image, label = np.ascontiguousarray(image), np.ascontiguousarray(label)
    if use_elastic:
        image, label = elastic_deform(image, label, rng)
    return image, label


# ---------------------------------------------------------------- dataset
class DrivePatches(Dataset):
    """Random patches from the DRIVE training images.

    vessel_bias: probability of centering a patch on a vessel pixel. 0.5 means
    half the patches are guaranteed to contain vessel, half are sampled
    uniformly so the model still sees background context. Set 0.0 to reproduce
    naive uniform sampling.
    """

    def __init__(self, images, annots, fovs, patch_size=48, patches_per_epoch=2000,
                 vessel_bias=0.5, augment_data=True, erosion_px=4, seed=0):
        if not annots:
            raise ValueError("DrivePatches needs annotations; the test split has none")
        self.patch_size = patch_size
        self.n = patches_per_epoch
        self.vessel_bias = vessel_bias
        self.augment_data = augment_data
        self.seed = seed

        self.images, self.labels, self.fovs = [], [], []
        for ip, ap, fp in zip(images, annots, fovs):
            self.images.append(preprocess_image(load_rgb(ip)))
            self.labels.append(load_binary(ap).astype(np.float32))
            self.fovs.append(erode_fov(load_binary(fp), erosion_px))

        half = patch_size // 2
        self.valid_any, self.valid_vessel = [], []
        for lab, fov in zip(self.labels, self.fovs):
            h, w = fov.shape
            ys, xs = np.nonzero(fov)
            keep = (ys >= half) & (ys < h - half) & (xs >= half) & (xs < w - half)
            self.valid_any.append((ys[keep], xs[keep]))
            vy, vx = np.nonzero(fov & (lab > 0))
            vkeep = (vy >= half) & (vy < h - half) & (vx >= half) & (vx < w - half)
            self.valid_vessel.append((vy[vkeep], vx[vkeep]))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # Deterministic per (seed, idx): reproducible regardless of worker count.
        rng = np.random.default_rng(self.seed * 1_000_003 + idx)
        i = int(rng.integers(len(self.images)))
        half = self.patch_size // 2

        pool = self.valid_vessel[i] if (rng.random() < self.vessel_bias
                                        and len(self.valid_vessel[i][0])) else self.valid_any[i]
        j = int(rng.integers(len(pool[0])))
        cy, cx = int(pool[0][j]), int(pool[1][j])
        top, left = cy - half, cx - half

        img = self.images[i][top:top + self.patch_size, left:left + self.patch_size]
        lab = self.labels[i][top:top + self.patch_size, left:left + self.patch_size]

        if self.augment_data:
            img, lab = augment(img, lab, rng)

        img = np.ascontiguousarray(img, dtype=np.float32)
        lab = np.ascontiguousarray((lab > 0.5).astype(np.float32))
        return torch.from_numpy(img).unsqueeze(0), torch.from_numpy(lab).unsqueeze(0)


if __name__ == "__main__":
    # Synthetic smoke test: confirms vessel bias actually reduces empty patches.
    rng = np.random.default_rng(0)
    H, W = 584, 565
    yy, xx = np.mgrid[0:H, 0:W]
    fov = (((xx - 282) ** 2 + (yy - 292) ** 2) < 270 ** 2)
    lab = np.zeros((H, W), bool)
    for _ in range(40):
        p1 = (int(rng.integers(80, 480)), int(rng.integers(80, 500)))
        p2 = (p1[0] + int(rng.integers(-120, 120)), p1[1] + int(rng.integers(-120, 120)))
        c = np.zeros((H, W), np.uint8)
        cv2.line(c, p1, p2, 1, 2)
        lab |= c.astype(bool)
    lab &= fov

    class Fake(DrivePatches):
        def __init__(self, vessel_bias):
            self.patch_size, self.n = 48, 400
            self.vessel_bias, self.augment_data, self.seed = vessel_bias, False, 0
            self.images = [np.zeros((H, W), np.float32)]
            self.labels = [lab.astype(np.float32)]
            self.fovs = [fov]
            half = 24
            ys, xs = np.nonzero(fov)
            keep = (ys >= half) & (ys < H - half) & (xs >= half) & (xs < W - half)
            self.valid_any = [(ys[keep], xs[keep])]
            vy, vx = np.nonzero(fov & lab)
            vk = (vy >= half) & (vy < H - half) & (vx >= half) & (vx < W - half)
            self.valid_vessel = [(vy[vk], vx[vk])]

    for bias in (0.0, 0.5):
        ds = Fake(bias)
        empty = sum(1 for k in range(len(ds)) if ds[k][1].sum() == 0)
        print(f"vessel_bias={bias}: {empty}/{len(ds)} patches contain no vessel")
