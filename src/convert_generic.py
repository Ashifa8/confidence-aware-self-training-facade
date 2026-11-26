"""
convert_generic.py

Prepare any facade dataset (for example ECP) so that the same training
scripts that ran on CMP Facade can use it unchanged.

The raw dataset can come in different shapes, so the script works out the
layout by itself:

1. Pairing. Every image-like file (.jpg, .jpeg, .png, .bmp) is either a photo
   or a mask. A file counts as a mask when its path or file name contains a
   word such as gt, label, mask, annot or seg. The mask name is cleaned (the
   word and its separator are removed) and paired with the photo that has the
   same cleaned name. Photos and masks that share a stem in one folder (a.jpg
   and a.png) are paired as well.

2. Mask format. Masks come in two forms:
   * indexed or grey masks, where the pixel value is the class;
   * colour masks, where every class has its own RGB colour.
   Colour masks are mapped to class numbers by collecting the colours over the
   whole dataset; rare colours (JPEG noise on the borders) are snapped to the
   nearest main colour.

3. Output. Photos are written as .jpg and masks as .png with class IDs
   0..C-1, plus label_map.json with the class names, pixel counts and
   frequencies. This is the same layout convert_masks.py writes for CMP, so
   make_splits.py, the loss class weights and every training script work as
   they are.

Usage:
    python convert_generic.py /path/to/raw --out data_prepared
    python convert_generic.py /path/to/raw --out data_prepared \
        --names window,wall,balcony,door,roof,sky,shop

Class names are matched to the classes in order of the mask value (or of the
colour sorted as an RGB tuple), so check the printed table and the preview
image before trusting the names.
"""

import argparse
import json
import os
import re

import numpy as np
from PIL import Image

IGNORE_INDEX = 255
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
MASK_WORDS = ("gt", "label", "labels", "mask", "masks", "annot", "annotation",
              "annotations", "seg", "segmentation", "groundtruth", "truth")
MAX_COLOURS = 32
MIN_COLOUR_SHARE = 0.0005


def tokens(text):
    """
    Split a path or file name into lower-case words.

    Args:
        text (str): a path or a name.

    Returns:
        list[str]: words made of letters only, for example "ECP_GT/img01"
        becomes ["ecp", "gt", "img"].
    """
    return re.findall(r"[a-z]+", text.lower())


def is_mask_path(relative_path):
    """
    Decide whether a file is a mask from its path.

    Args:
        relative_path (str): path of the file relative to the dataset root.

    Returns:
        bool: True if any folder or file-name word is a mask word.
    """
    return any(word in MASK_WORDS for word in tokens(relative_path))


def clean_key(relative_path):
    """
    Build the key that pairs a photo with its mask.

    The extension, the folder names and every mask word are removed, so
    "gt/img_001_mask.png" and "images/img_001.jpg" both give "img001".

    Args:
        relative_path (str): path relative to the dataset root.

    Returns:
        str: the pairing key.
    """
    stem = os.path.splitext(os.path.basename(relative_path))[0].lower()
    parts = [p for p in re.split(r"[^a-z0-9]+", stem) if p and p not in MASK_WORDS]
    return "".join(parts)


def find_pairs(root):
    """
    Find every (photo, mask) pair under the dataset root.

    Args:
        root (str): folder with the extracted dataset.

    Returns:
        tuple[list[tuple[str, str]], list[str], list[str]]: the pairs as
        absolute paths, photos without a mask, masks without a photo.
    """
    photos, masks = {}, {}
    for folder, _, files in os.walk(root):
        for name in files:
            if not name.lower().endswith(IMAGE_EXTENSIONS):
                continue
            path = os.path.join(folder, name)
            relative = os.path.relpath(path, root)
            key = clean_key(relative)
            if is_mask_path(relative):
                masks[key] = path
            elif key in photos and not name.lower().endswith((".jpg", ".jpeg")):
                # same stem as a jpg photo: this png/bmp is the mask
                masks[key] = path
            elif key in photos:
                masks[key] = photos[key]
                photos[key] = path
            else:
                photos[key] = path

    # A photo and its mask that share a stem in one folder (a.jpg, a.png)
    # land in `photos` first; separate them by extension.
    for key, path in list(photos.items()):
        if key in masks and masks[key] == path:
            del masks[key]
    pairs = [(photos[k], masks[k]) for k in sorted(photos) if k in masks and photos[k] != masks[k]]
    unpaired_photos = [photos[k] for k in sorted(photos) if k not in masks]
    unpaired_masks = [masks[k] for k in sorted(masks) if k not in photos]
    return pairs, unpaired_photos, unpaired_masks


def load_mask_array(path):
    """
    Read a mask file as an array.

    Args:
        path (str): mask file.

    Returns:
        numpy.ndarray: (H, W) integer array for indexed or grey masks, or
        (H, W, 3) uint8 array for colour masks. Indexed (palette) masks keep
        their palette indices, not their colours.
    """
    image = Image.open(path)
    if image.mode in ("P", "L", "I", "I;16", "1"):
        return np.array(image)
    if image.mode == "RGBA":
        image = image.convert("RGB")
    array = np.array(image.convert("RGB"))
    if array.ndim == 3 and np.all(array[..., 0] == array[..., 1]) and np.all(array[..., 1] == array[..., 2]):
        return array[..., 0]
    return array


def pack_colours(array):
    """
    Turn an (H, W, 3) colour array into one integer per pixel.

    Args:
        array (numpy.ndarray): uint8 colour array.

    Returns:
        numpy.ndarray: (H, W) int64 array, value = R * 65536 + G * 256 + B.
    """
    a = array.astype(np.int64)
    return a[..., 0] * 65536 + a[..., 1] * 256 + a[..., 2]


def collect_values(mask_paths):
    """
    Count how often each mask value (or colour) occurs in the whole dataset.

    Args:
        mask_paths (list[str]): all mask files.

    Returns:
        tuple[dict[int, int], bool]: pixel counts per value, and True if the
        masks are colour masks (values are then packed RGB numbers).
    """
    counts, is_colour = {}, False
    for path in mask_paths:
        array = load_mask_array(path)
        if array.ndim == 3:
            is_colour = True
            array = pack_colours(array)
        values, freq = np.unique(array, return_counts=True)
        for v, c in zip(values.tolist(), freq.tolist()):
            counts[v] = counts.get(v, 0) + c
    return counts, is_colour


def choose_main_values(counts, ignore_values):
    """
    Decide which values are classes and which are noise.

    Values that cover at least MIN_COLOUR_SHARE of all pixels are classes
    (at most MAX_COLOURS of them, the most frequent first). Everything else
    is snapped to the nearest class later, or ignored for indexed masks.

    Args:
        counts (dict[int, int]): pixel counts per value.
        ignore_values (list[int]): values the user wants ignored.

    Returns:
        list[int]: the class values, sorted ascending so the class order is
        the same on every run.
    """
    total = sum(counts.values())
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    main = [v for v, c in ranked if c / total >= MIN_COLOUR_SHARE and v not in ignore_values]
    return sorted(main[:MAX_COLOURS])


def encode_mask(array, class_values, is_colour, ignore_values):
    """
    Convert one mask to class IDs 0..C-1.

    Args:
        array (numpy.ndarray): mask as returned by load_mask_array.
        class_values (list[int]): the class values from choose_main_values.
        is_colour (bool): whether `array` holds colours.
        ignore_values (list[int]): values that become 255.

    Returns:
        numpy.ndarray: (H, W) uint8 mask with IDs 0..C-1 and 255 for ignore.
    """
    if is_colour:
        if array.ndim == 2:
            array = np.stack([array] * 3, axis=-1)
        packed = pack_colours(array)
    else:
        packed = array.astype(np.int64)

    out = np.full(packed.shape, IGNORE_INDEX, dtype=np.uint8)
    lookup = {v: i for i, v in enumerate(class_values)}
    for v, i in lookup.items():
        out[packed == v] = i

    known = np.isin(packed, class_values)
    skip = np.isin(packed, ignore_values) if ignore_values else np.zeros_like(known)
    stray = ~known & ~skip
    if is_colour and stray.any():
        centres = np.array([[(v >> 16) & 255, (v >> 8) & 255, v & 255] for v in class_values])
        pixels = array[stray].astype(np.int64)
        distance = ((pixels[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
        out[stray] = distance.argmin(1).astype(np.uint8)
    return out


def resized_size(width, height, short_side):
    """
    Work out the new size that puts the shorter side at `short_side` pixels.

    Args:
        width (int): current width.
        height (int): current height.
        short_side (int): wanted length of the shorter side.

    Returns:
        tuple[int, int]: (new width, new height); images that are already
        small enough are not upscaled.
    """
    if min(width, height) <= short_side:
        return width, height
    scale = short_side / min(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def value_label(value, is_colour):
    """
    Describe a class value for the printed table.

    Args:
        value (int): class value or packed colour.
        is_colour (bool): whether the value is a packed colour.

    Returns:
        str: "RGB(r,g,b)" for colours, the number for indexed masks.
    """
    if is_colour:
        return f"RGB({(value >> 16) & 255},{(value >> 8) & 255},{value & 255})"
    return str(value)


def save_preview(pairs_out, class_values, is_colour, path, count=4):
    """
    Save a picture of a few photos next to their converted masks.

    Args:
        pairs_out (list[tuple[str, str]]): converted (photo, mask) paths.
        class_values (list[int]): the class values, only its length is used.
        is_colour (bool): unused, kept for a uniform call.
        path (str): output .png file.
        count (int): how many pairs to show.
    """
    rng = np.random.RandomState(0)
    palette = rng.randint(40, 230, size=(256, 3)).astype(np.uint8)
    palette[IGNORE_INDEX] = (0, 0, 0)
    rows = []
    for img_path, mask_path in pairs_out[:count]:
        image = Image.open(img_path).convert("RGB").resize((256, 256))
        mask = Image.open(mask_path).resize((256, 256), Image.NEAREST)
        coloured = Image.fromarray(palette[np.array(mask)])
        row = Image.new("RGB", (512, 256))
        row.paste(image, (0, 0))
        row.paste(coloured, (256, 0))
        rows.append(np.array(row))
    if rows:
        Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def main():
    """Pair the files, discover the classes, convert everything, write label_map.json."""
    parser = argparse.ArgumentParser(description="Prepare a facade dataset for the pipeline.")
    parser.add_argument("raw_root", help="folder with the extracted dataset")
    parser.add_argument("--out", default="data_prepared")
    parser.add_argument("--short-side", type=int, default=512)
    parser.add_argument("--names", default=None,
                        help="comma-separated class names in class order")
    parser.add_argument("--ignore-values", type=int, nargs="*", default=[],
                        help="mask values (packed RGB for colour masks) to ignore")
    args = parser.parse_args()

    pairs, lonely_photos, lonely_masks = find_pairs(args.raw_root)
    print(f"pairs found: {len(pairs)} | photos without mask: {len(lonely_photos)} "
          f"| masks without photo: {len(lonely_masks)}")
    if not pairs:
        print("\nNo image/mask pairs could be matched. First files in the folder:")
        shown = 0
        for folder, _, files in os.walk(args.raw_root):
            for name in sorted(files)[:3]:
                print("  ", os.path.relpath(os.path.join(folder, name), args.raw_root))
                shown += 1
            if shown > 30:
                break
        raise SystemExit("Send this listing so the pairing rule can be adjusted.")

    counts, is_colour = collect_values([m for _, m in pairs])
    class_values = choose_main_values(counts, args.ignore_values)
    names = args.names.split(",") if args.names else [f"class{i}" for i in range(len(class_values))]
    if len(names) != len(class_values):
        raise SystemExit(f"--names has {len(names)} names but the masks have "
                         f"{len(class_values)} classes: "
                         f"{[value_label(v, is_colour) for v in class_values]}")

    os.makedirs(args.out, exist_ok=True)
    totals = np.zeros(256, dtype=np.int64)
    converted = []
    for number, (img_path, mask_path) in enumerate(pairs, start=1):
        stem = f"img{number:04d}"
        image = Image.open(img_path).convert("RGB")
        mask = Image.fromarray(encode_mask(load_mask_array(mask_path), class_values,
                                           is_colour, args.ignore_values), mode="L")
        if mask.size != image.size:
            mask = mask.resize(image.size, Image.NEAREST)
        new_size = resized_size(image.width, image.height, args.short_side)
        if new_size != image.size:
            image = image.resize(new_size, Image.BILINEAR)
            mask = mask.resize(new_size, Image.NEAREST)
        out_img = os.path.join(args.out, stem + ".jpg")
        out_mask = os.path.join(args.out, stem + ".png")
        image.save(out_img, quality=95)
        mask.save(out_mask)
        totals += np.bincount(np.array(mask).ravel(), minlength=256)
        converted.append((out_img, out_mask))

    class_pixels = totals[:len(class_values)]
    frequencies = class_pixels / max(class_pixels.sum(), 1)
    label_map = {
        "ignore_index": IGNORE_INDEX,
        "num_classes": len(class_values),
        "classes": [
            {"index": i, "raw_id": int(v), "raw_value": value_label(v, is_colour),
             "name": names[i], "pixels": int(class_pixels[i]), "frequency": float(frequencies[i])}
            for i, v in enumerate(class_values)
        ],
        "resized_short_side": args.short_side,
        "mask_type": "colour" if is_colour else "indexed",
    }
    with open(os.path.join(args.out, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=2)
    save_preview(converted, class_values, is_colour, os.path.join(args.out, "preview.png"))

    print(f"\nmask type: {label_map['mask_type']} | classes: {len(class_values)} "
          f"| ignored pixels: {int(totals[IGNORE_INDEX])}")
    print(f"{'index':>5}  {'raw value':16s} {'name':12s} {'share':>7}")
    for e in label_map["classes"]:
        print(f"{e['index']:>5}  {e['raw_value']:16s} {e['name']:12s} {100 * e['frequency']:6.2f}%")


if __name__ == "__main__":
    main()
