"""
convert_masks.py

Turn the raw CMP Facade files into the form the training scripts expect.

Two things happen here:

1. Class IDs are shifted. The raw masks store labels 1..12 (see
   label_names.txt), but PyTorch's cross-entropy expects 0..C-1, so every
   pixel is reduced by one and ends up in 0..11. Any pixel that is not in
   1..12 is written as 255, which every loss and metric in this project
   treats as "ignore". The raw data checked clean (no such pixels), but the
   rule stays in so a corrupt file is skipped instead of silently becoming
   a wrong class.

2. Images are optionally shrunk so that their shorter side is `--short-side`
   pixels. The raw images have 467 different sizes and are about 0.7
   megapixels each; decoding them at full size every epoch is the slowest
   part of training on a Kaggle GPU, where only two CPU cores are available.
   Images are resized with bilinear interpolation, masks with nearest
   neighbour, because averaging two class IDs would invent a third class.
   This is a preprocessing step and must be reported in the paper.

Usage:
    python convert_masks.py /path/to/raw --out data_prepared
    python convert_masks.py /path/to/raw --out data_prepared --no-resize

Output layout (mirrors the raw layout, so split IDs stay valid):
    data_prepared/base/cmp_b0001.jpg      resized image
    data_prepared/base/cmp_b0001.png      mask with class IDs 0..11
    data_prepared/extended/...
    data_prepared/label_map.json          class names, index, pixel counts
"""

import argparse
import glob
import json
import os

import numpy as np
from PIL import Image

# Treated as "ignore" by the losses and by every metric.
IGNORE_INDEX = 255


def read_label_names(raw_root):
    """
    Read label_names.txt and return the class names in training order.

    The file has one class per line in the format
    `[label_id] [class_name] [label_z_order]`, with label_id running 1..12.
    Training uses 0..11, so the class at raw ID i becomes index i - 1.

    Args:
        raw_root (str): folder holding the extracted dataset.

    Returns:
        list[str]: class names, position 0 holding the class with raw ID 1.

    Raises:
        SystemExit: if the file is missing or the IDs are not exactly 1..12.
    """
    matches = glob.glob(os.path.join(raw_root, "**", "label_names.txt"), recursive=True)
    if not matches:
        raise SystemExit(f"label_names.txt not found under {raw_root}")

    by_id = {}
    with open(matches[0]) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit():
                by_id[int(parts[0])] = parts[1]

    expected = set(range(1, 13))
    if set(by_id) != expected:
        raise SystemExit(
            f"Expected raw label IDs {sorted(expected)}, found {sorted(by_id)}. "
            "The conversion assumes the standard CMP label file; check the dataset."
        )
    return [by_id[i] for i in range(1, 13)]


def resized_size(width, height, short_side):
    """
    Work out the new size that puts the shorter side at `short_side` pixels.

    The aspect ratio is kept, and images whose shorter side is already at or
    below the target are left alone, so nothing is ever upscaled.

    Args:
        width (int): current width.
        height (int): current height.
        short_side (int): wanted length of the shorter side.

    Returns:
        tuple[int, int]: (new width, new height).
    """
    if min(width, height) <= short_side:
        return width, height
    scale = short_side / min(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def convert_one(img_path, mask_path, out_img_path, out_mask_path, short_side):
    """
    Convert one image and its mask, and count the pixels of each class.

    Args:
        img_path (str): raw .jpg file.
        mask_path (str): raw .png mask with class IDs 1..12.
        out_img_path (str): where to write the converted image.
        out_mask_path (str): where to write the converted mask.
        short_side (int or None): target shorter side, or None to keep the size.

    Returns:
        numpy.ndarray: length-256 array counting pixels per output value,
        so index 0..11 are the classes and index 255 is ignore.
    """
    image = Image.open(img_path).convert("RGB")
    mask_raw = np.array(Image.open(mask_path))

    # Shift 1..12 down to 0..11 and send anything unexpected to ignore.
    mask = np.full(mask_raw.shape, IGNORE_INDEX, dtype=np.uint8)
    valid = (mask_raw >= 1) & (mask_raw <= 12)
    mask[valid] = mask_raw[valid] - 1

    mask_image = Image.fromarray(mask, mode="L")
    if short_side is not None:
        new_size = resized_size(image.width, image.height, short_side)
        if new_size != image.size:
            image = image.resize(new_size, Image.BILINEAR)
            # Nearest neighbour only: interpolating class IDs would create
            # labels that do not exist.
            mask_image = mask_image.resize(new_size, Image.NEAREST)

    os.makedirs(os.path.dirname(out_img_path), exist_ok=True)
    image.save(out_img_path, quality=95)
    mask_image.save(out_mask_path)

    return np.bincount(np.array(mask_image).ravel(), minlength=256)


def main():
    """Convert every image/mask pair and write label_map.json."""
    parser = argparse.ArgumentParser(description="Prepare CMP Facade masks and images.")
    parser.add_argument("raw_root", help="folder with the extracted dataset")
    parser.add_argument("--out", default="data_prepared", help="output folder")
    parser.add_argument("--short-side", type=int, default=512,
                        help="resize so the shorter side is this many pixels")
    parser.add_argument("--no-resize", action="store_true",
                        help="keep the original image sizes")
    args = parser.parse_args()

    class_names = read_label_names(args.raw_root)
    short_side = None if args.no_resize else args.short_side

    pairs = []
    for img_path in sorted(glob.glob(os.path.join(args.raw_root, "**", "*.jpg"), recursive=True)):
        mask_path = os.path.splitext(img_path)[0] + ".png"
        if os.path.exists(mask_path):
            pairs.append((img_path, mask_path))
    if not pairs:
        raise SystemExit(f"No image/mask pairs found under {args.raw_root}")

    totals = np.zeros(256, dtype=np.int64)
    for i, (img_path, mask_path) in enumerate(pairs, start=1):
        rel = os.path.relpath(os.path.splitext(img_path)[0], args.raw_root)
        totals += convert_one(
            img_path,
            mask_path,
            os.path.join(args.out, rel + ".jpg"),
            os.path.join(args.out, rel + ".png"),
            short_side,
        )
        if i % 100 == 0 or i == len(pairs):
            print(f"converted {i}/{len(pairs)}")

    # Class frequencies drive the class weights used by the loss, so they are
    # computed once here instead of being recomputed during training.
    class_pixels = totals[:len(class_names)]
    frequencies = class_pixels / max(class_pixels.sum(), 1)

    label_map = {
        "ignore_index": IGNORE_INDEX,
        "num_classes": len(class_names),
        "classes": [
            {
                "index": i,
                "raw_id": i + 1,
                "name": name,
                "pixels": int(class_pixels[i]),
                "frequency": float(frequencies[i]),
            }
            for i, name in enumerate(class_names)
        ],
        "resized_short_side": short_side,
    }
    with open(os.path.join(args.out, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=2)

    print(f"\nignored pixels: {int(totals[IGNORE_INDEX])}")
    print(f"{'index':>5}  {'name':12s}  {'share':>7}")
    for entry in label_map["classes"]:
        print(f"{entry['index']:>5}  {entry['name']:12s}  {100 * entry['frequency']:6.2f}%")


if __name__ == "__main__":
    main()
