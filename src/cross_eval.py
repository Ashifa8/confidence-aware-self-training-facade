"""
cross_eval.py

Cross-dataset test: models trained on CMP Facade are evaluated, without any
further training, on a second facade dataset (for example Irregular Facades,
IRFs). This measures how well each model generalises to facades it has never
seen, and whether the semi-supervised students generalise better than the
supervised teachers trained on the same labelled images.

The two datasets use different classes, so both are mapped to a small shared
set before scoring:

* every CMP prediction is mapped to a shared class (CMP_TO_SHARED);
* every target label is mapped to a shared class by its name; target classes
  with no CMP counterpart (plant, fence in IRFs) are ignored (255).

Scores are computed only on the shared classes: background, wall, window, door.

Usage:
    python cross_eval.py --data target_prepared --model sup_r10=path/best.pt \
        --model st_r10=path/best.pt --out cross_results.json
"""

import argparse
import glob
import json
import os

import numpy as np
import torch
from PIL import Image

from datasets import to_tensors
from metrics import ConfusionMatrixMeter
from models import build_model

IGNORE_INDEX = 255
SHARED = ["background", "wall", "window", "door"]

CMP_CLASSES = ["background", "facade", "window", "door", "cornice", "sill",
               "balcony", "blind", "deco", "molding", "pillar", "shop"]

# Facade parts that are part of the wall surface become "wall"; blinds
# (shutters) and shop fronts are glazed openings and become "window".
CMP_TO_SHARED = {
    "background": "background", "facade": "wall", "cornice": "wall", "sill": "wall",
    "deco": "wall", "molding": "wall", "pillar": "wall", "balcony": "wall",
    "window": "window", "blind": "window", "shop": "window", "door": "door",
}

# IRFs colours (from the dataset description) -> class name.
IRFS_PALETTE = {
    "RGB(0,0,0)": "background", "RGB(128,0,128)": "plant", "RGB(128,0,0)": "wall",
    "RGB(0,128,0)": "window", "RGB(128,128,0)": "door", "RGB(0,0,128)": "fence",
}


def target_lookup(label_map):
    """
    Build the table that turns a target class ID into a shared class ID.

    A class is named from the IRFs palette when its colour matches, otherwise
    from the name stored in label_map.json.

    Args:
        label_map (dict): label_map.json of the prepared target dataset.

    Returns:
        tuple[numpy.ndarray, list[str]]: a 256-entry lookup (255 = ignore) and
        the name used for every target class.
    """
    lookup = np.full(256, IGNORE_INDEX, dtype=np.uint8)
    names = []
    for c in label_map["classes"]:
        name = IRFS_PALETTE.get(c.get("raw_value", ""), c["name"]).lower()
        names.append(name)
        if name in SHARED:
            lookup[c["index"]] = SHARED.index(name)
    return lookup, names


def cmp_lookup(class_names):
    """
    Build the table that turns a CMP prediction into a shared class ID.

    Args:
        class_names (list[str]): CMP class names in model output order.

    Returns:
        numpy.ndarray: one shared class ID per CMP class.
    """
    return np.array([SHARED.index(CMP_TO_SHARED[n]) for n in class_names], dtype=np.int64)


def class_names_for(checkpoint):
    """
    Read the CMP class order stored next to a checkpoint.

    Args:
        checkpoint (str): path of best.pt.

    Returns:
        list[str]: class names from results.json, or the standard CMP order.
    """
    results = os.path.join(os.path.dirname(checkpoint), "results.json")
    if os.path.exists(results):
        names = json.load(open(results)).get("class_names")
        if names and len(names) == len(CMP_CLASSES):
            return names
    return CMP_CLASSES


@torch.no_grad()
def predict(model, image):
    """
    Predict one image, averaging it with its horizontal mirror.

    Args:
        model (torch.nn.Module): network in eval mode.
        image (torch.Tensor): (1, 3, H, W).

    Returns:
        numpy.ndarray: (H, W) predicted CMP class IDs.
    """
    with torch.autocast("cuda", enabled=image.is_cuda):
        straight = model(image).float().softmax(1)
        mirrored = model(torch.flip(image, dims=[3])).float().softmax(1)
    probabilities = 0.5 * (straight + torch.flip(mirrored, dims=[3]))
    return probabilities.argmax(1)[0].cpu().numpy()


def evaluate(checkpoint, stems, target_table, device):
    """
    Score one CMP checkpoint on every image of the target dataset.

    Args:
        checkpoint (str): path of best.pt (12 CMP classes, CA + skip attention).
        stems (list[str]): image paths without extension.
        target_table (numpy.ndarray): target ID -> shared ID lookup.
        device (str): "cuda" or "cpu".

    Returns:
        dict: mIoU, Dice, pixel accuracy, per-class IoU and per-image mIoU.
    """
    model = build_model(len(CMP_CLASSES), "resnet50", "ca", pretrained=False,
                        skip_attention=True).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
    model.eval()
    to_shared = cmp_lookup(class_names_for(checkpoint))

    meter = ConfusionMatrixMeter(len(SHARED))
    per_image = []
    for stem in stems:
        image = Image.open(stem + ".jpg").convert("RGB")
        mask = Image.open(stem + ".png")
        image_tensor, mask_tensor = to_tensors(image, mask, True)
        prediction = to_shared[predict(model, image_tensor[None].to(device))]
        truth = target_table[mask_tensor.numpy().astype(np.int64)]
        meter.update(prediction, truth)
        single = ConfusionMatrixMeter(len(SHARED))
        single.update(prediction, truth)
        per_image.append(float(np.nanmean(single.per_class_iou())))

    iou = meter.per_class_iou()
    dice = meter.per_class_dice()
    matrix = meter.matrix
    return {
        "miou": float(np.nanmean(iou)),
        "dice": float(np.nanmean(dice)),
        "pixel_accuracy": float(np.trace(matrix) / max(matrix.sum(), 1)),
        "per_class_iou": {n: float(v) for n, v in zip(SHARED, iou)},
        "per_image_miou": per_image,
        "confusion": matrix.tolist(),
    }


def main():
    """Evaluate every given checkpoint and write one JSON and one CSV table."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="prepared target dataset (convert_generic.py)")
    p.add_argument("--model", action="append", required=True, help="name=path/to/best.pt")
    p.add_argument("--out", default="cross_results.json")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    label_map = json.load(open(os.path.join(a.data, "label_map.json")))
    table, names = target_lookup(label_map)
    print("target classes:", names, "| scored as:", SHARED,
          "| ignored:", [n for n in names if n not in SHARED])
    stems = sorted(p[:-4] for p in glob.glob(os.path.join(a.data, "*.jpg")))

    results = {}
    for item in a.model:
        name, path = item.split("=", 1)
        results[name] = evaluate(path, stems, table, device)
        r = results[name]
        print(f"{name:22s} mIoU {100 * r['miou']:5.1f} | Dice {100 * r['dice']:5.1f} | "
              f"PixAcc {100 * r['pixel_accuracy']:5.1f} | " +
              " ".join(f"{k} {100 * v:4.1f}" for k, v in r["per_class_iou"].items()), flush=True)

    json.dump({"images": len(stems), "shared_classes": SHARED, "target_classes": names,
               "cmp_to_shared": CMP_TO_SHARED, "results": results}, open(a.out, "w"))
    with open(os.path.splitext(a.out)[0] + ".csv", "w") as f:
        f.write("Model,mIoU,Dice,PixAcc," + ",".join(SHARED) + "\n")
        for name, r in results.items():
            f.write(f"{name},{100 * r['miou']:.1f},{100 * r['dice']:.1f},{100 * r['pixel_accuracy']:.1f},"
                    + ",".join(f"{100 * r['per_class_iou'][k]:.1f}" for k in SHARED) + "\n")
    print("written:", a.out)


if __name__ == "__main__":
    main()
