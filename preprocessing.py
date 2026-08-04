import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def extract_green_channel(rgb_image):
    """images load as RGB,, green has best vessel contrast"""
    return rgb_image[:, :, 1]


def apply_clahe(green_channel, clip_limit=2.0, tile_grid_size=(8, 8)):
    """clahe"""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(green_channel)


def erode_fov_mask(fov_mask, erosion_px=4):
    """shrink fov mask by erosion_px"""
    kernel = np.ones((erosion_px * 2 + 1, erosion_px * 2 + 1), np.uint8)
    binary_mask = (fov_mask > 0).astype(np.uint8)
    return cv2.erode(binary_mask, kernel, iterations=1)


def random_patch_coords(eroded_fov, patch_size=48, rng=None):
    """pick random top-left corner so patch inside  eroded fov"""
    rng = rng or np.random.default_rng()
    h, w = eroded_fov.shape
    half = patch_size // 2

    valid_ys, valid_xs = np.where(eroded_fov > 0)
    in_bounds = (
        (valid_ys >= half) & (valid_ys < h - half) &
        (valid_xs >= half) & (valid_xs < w - half)
    )
    valid_ys, valid_xs = valid_ys[in_bounds], valid_xs[in_bounds]

    if len(valid_ys) == 0:
        raise ValueError("no valid patch location/fov too small for patch_size")

    idx = rng.integers(len(valid_ys))
    cy, cx = int(valid_ys[idx]), int(valid_xs[idx])
    return cy - half, cx - half


def extract_patch(image, top, left, patch_size=48):
    return image[top:top + patch_size, left:left + patch_size]


def _elastic_deform(image, label, rng, alpha=8, sigma=3):
    """warp img + label by  same displacement field."""
    shape = image.shape
    dx = gaussian_filter((rng.random(shape) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((rng.random(shape) * 2 - 1), sigma) * alpha
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = (y + dy).reshape(-1, 1), (x + dx).reshape(-1, 1)
    # order=1 (linear) for the image, order=0 (nearest) for the label so it stays binary
    warped_image = map_coordinates(image, indices, order=1, mode="reflect").reshape(shape)
    warped_label = map_coordinates(label, indices, order=0, mode="reflect").reshape(shape)
    return warped_image, warped_label


def random_augment(image_patch, label_patch, rng=None):
    """
    flip/rotate /deform w  random parameters on
    every call
    """
    rng = rng or np.random.default_rng()

    if rng.random() < 0.5:
        image_patch = np.fliplr(image_patch)
        label_patch = np.fliplr(label_patch)
    if rng.random() < 0.5:
        image_patch = np.flipud(image_patch)
        label_patch = np.flipud(label_patch)

    k = int(rng.integers(0, 4))  # 0/90/180/270 degrees
    image_patch = np.rot90(image_patch, k)
    label_patch = np.rot90(label_patch, k)

    image_patch, label_patch = _elastic_deform(image_patch, label_patch, rng)

    return image_patch, label_patch


def preprocess_and_sample_patch(rgb_image, fov_mask, label_mask,
                                 patch_size=48, augment=True, rng=None):
    """basically raw image then one ready-to-train (image_patch, label_patch) pair."""
    rng = rng or np.random.default_rng()

    green = extract_green_channel(rgb_image)
    enhanced = apply_clahe(green)
    eroded_fov = erode_fov_mask(fov_mask)

    top, left = random_patch_coords(eroded_fov, patch_size, rng)
    image_patch = extract_patch(enhanced, top, left, patch_size)
    label_patch = extract_patch(label_mask, top, left, patch_size)

    if augment:
        image_patch, label_patch = random_augment(image_patch, label_patch, rng)

    image_patch = image_patch.astype(np.float32) / 255.0
    label_patch = (label_patch > 0).astype(np.float32)

    return image_patch, label_patch


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    fake_rgb = rng.integers(0, 255, size=(584, 565, 3), dtype=np.uint8)

    yy, xx = np.mgrid[0:584, 0:565]
    fake_fov = ((xx - 282) ** 2 + (yy - 292) ** 2 < 270 ** 2).astype(np.uint8) * 255

    fake_label = (rng.random((584, 565)) < 0.0005).astype(np.uint8) * 255

    n_checks = 200
    shapes_ok, ranges_ok, vessel_hits = 0, 0, 0
    for _ in range(n_checks):
        img_patch, lbl_patch = preprocess_and_sample_patch(fake_rgb, fake_fov, fake_label)
        shapes_ok += img_patch.shape == (48, 48) and lbl_patch.shape == (48, 48)
        ranges_ok += (0.0 <= img_patch.min() and img_patch.max() <= 1.0
                      and set(np.unique(lbl_patch)).issubset({0.0, 1.0}))
        vessel_hits += lbl_patch.sum() > 0

    print(f"patches sampled:         {n_checks}")
    print(f"correct shape (48,48):   {shapes_ok}/{n_checks}")
    print(f"value ranges correct:    {ranges_ok}/{n_checks}")
    print(f"patches containing a vessel pixel: {vessel_hits}/{n_checks} ")

    assert shapes_ok == n_checks, "some patches came out w wrong shape"
    assert ranges_ok == n_checks, "some patches have out-of-range values"
    print("\nChecks passed.")
