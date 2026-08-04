import glob
import os

import numpy as np
from PIL import Image

DATA_ROOT = "/content/drive/MyDrive/enpm703-project/data/DRIVE"


def find_files(folder):
    """Sorted list of image files in a folder, whatever the extension."""
    exts = ("*.tif", "*.tiff", "*.gif", "*.png", "*.jpg")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(files)


def check_split(split_name, subfolders):
    print(f"\n--- {split_name} ---")
    counts = {}
    for name in subfolders:
        folder = os.path.join(DATA_ROOT, split_name, name)
        if not os.path.isdir(folder):
            print(f"  MISSING folder: {folder}")
            counts[name] = 0
            continue
        files = find_files(folder)
        counts[name] = len(files)
        print(f"  {name}: {len(files)} files")

    if len(set(counts.values())) > 1:
        print(f"  WARNING: mismatched counts across subfolders -- "
              f"every subfolder should have one file per image: {counts}")

    return counts


def inspect_one_pair(split_name, image_subfolder, annotation_subfolder):
    """Load one image + its annotation, print shape/dtype/value range."""
    image_files = find_files(os.path.join(DATA_ROOT, split_name, image_subfolder))
    annot_files = find_files(os.path.join(DATA_ROOT, split_name, annotation_subfolder))

    if not image_files or not annot_files:
        print("\n  Can't inspect a sample pair -- one of the folders is empty.")
        return

    image = np.array(Image.open(image_files[0]))
    annotation = np.array(Image.open(annot_files[0]))

    print(f"\n  Sample image:      {os.path.basename(image_files[0])}")
    print(f"    shape={image.shape}, dtype={image.dtype}, "
          f"range=[{image.min()}, {image.max()}]")
    print(f"  Sample annotation: {os.path.basename(annot_files[0])}")
    print(f"    shape={annotation.shape}, dtype={annotation.dtype}, "
          f"range=[{annotation.min()}, {annotation.max()}]")

    if image.shape[:2] != annotation.shape[:2]:
        print("    WARNING: image and annotation spatial size don't match!")
    else:
        print("    Image and annotation sizes match.")


if __name__ == "__main__":
    if not os.path.isdir(DATA_ROOT):
        print(f"'{DATA_ROOT}' not found. Download DRIVE from "
              f"https://drive.grand-challenge.org/ (or the Kaggle mirror) "
              f"and place it there, following the layout in this file's "
              f"docstring, before running this again.")
    else:
        check_split("training", ["images", "1st_manual", "mask"])
        check_split("test", ["images", "1st_manual", "2nd_manual", "mask"])
        inspect_one_pair("training", "images", "1st_manual")
