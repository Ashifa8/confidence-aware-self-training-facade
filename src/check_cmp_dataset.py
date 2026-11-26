"""
check_cmp_dataset.py

Quick sanity check for the CMP Facade Database before any training.
It answers four questions:
  1. How many images and label masks are there, and does every image have a mask?
  2. Are the masks class-ID images (indexed/grayscale) or RGB color images?
  3. Which pixel values (class IDs) appear, and how often (class balance)?
  4. What sizes do the images have?

Usage (Kaggle / Colab / local):
    python check_cmp_dataset.py /path/to/extracted/folder

The folder can contain both 'base' and 'extended' after unzipping;
the script searches all subfolders.
"""

import sys
import os
import glob
from collections import Counter

import numpy as np
from PIL import Image


def find_pairs(root):
    """
    Walk through 'root' and pair every .jpg image with the .png mask that has
    the same file name (CMP stores e.g. cmp_b0001.jpg and cmp_b0001.png).

    Returns:
        pairs   : list of (image_path, mask_path) tuples
        missing : list of image paths that have no matching mask
    """
    images = sorted(glob.glob(os.path.join(root, "**", "*.jpg"), recursive=True))
    pairs, missing = [], []
    for img_path in images:
        mask_path = os.path.splitext(img_path)[0] + ".png"
        if os.path.exists(mask_path):
            pairs.append((img_path, mask_path))
        else:
            missing.append(img_path)
    return pairs, missing


def read_label_names(root):
    """
    Read label_names.txt if it exists. According to the dataset readme, each
    line has the form: [label_id] [class_name] [label_z_order].

    Returns a dict {label_id: class_name}, or an empty dict if not found.
    """
    files = glob.glob(os.path.join(root, "**", "label_names.txt"), recursive=True)
    if not files:
        return {}
    names = {}
    with open(files[0]) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit():
                names[int(parts[0])] = parts[1]
    print(f"label_names.txt found at: {files[0]}")
    return names


def inspect_masks(pairs):
    """
    Open every mask and record:
      - its PIL mode ('P' or 'L' = class IDs, 'RGB' = color mask that needs conversion)
      - the pixel count of every value (only for single-channel masks)
      - the image size, and whether image and mask sizes match

    Returns (mode_counter, pixel_counter, size_counter, size_mismatches).
    """
    modes, pixels, sizes = Counter(), Counter(), Counter()
    mismatches = []
    for img_path, mask_path in pairs:
        mask = Image.open(mask_path)
        img = Image.open(img_path)
        modes[mask.mode] += 1
        sizes[img.size] += 1
        if img.size != mask.size:
            mismatches.append(os.path.basename(img_path))
        if mask.mode in ("P", "L"):
            values, counts = np.unique(np.array(mask), return_counts=True)
            for v, c in zip(values, counts):
                pixels[int(v)] += int(c)
    return modes, pixels, sizes, mismatches


def main():
    if len(sys.argv) < 2:
        print("Usage: python check_cmp_dataset.py /path/to/dataset")
        sys.exit(1)
    root = sys.argv[1]

    pairs, missing = find_pairs(root)
    print(f"\nImage-mask pairs found : {len(pairs)}")
    print(f"Images without a mask  : {len(missing)}")

    names = read_label_names(root)
    modes, pixels, sizes, mismatches = inspect_masks(pairs)

    print(f"\nMask modes: {dict(modes)}")
    if "RGB" in modes:
        print("  -> Some masks are RGB colour images; they must be converted to class IDs.")

    print(f"Image/mask size mismatches: {len(mismatches)}")
    print(f"Distinct image sizes: {len(sizes)} (5 most common: {sizes.most_common(5)})")

    if pixels:
        total = sum(pixels.values())
        print("\nClass-ID pixel distribution:")
        for v in sorted(pixels):
            label = names.get(v, "?")
            print(f"  id {v:3d}  {label:12s}  {100 * pixels[v] / total:6.2f}%")


if __name__ == "__main__":
    main()
