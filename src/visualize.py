"""
visualize.py

Qualitative figure: for a few test images, show the image, the ground truth,
the prediction of the supervised model and the prediction of a
semi-supervised model side by side.

The images are the ones where the semi-supervised model improves most over
the supervised one AND a few where it is worse, picked automatically by
per-image mIoU on the test set. Showing the failures next to the successes
is what keeps the figure honest; pass --ids to show chosen images instead.
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch
from torch.utils.data import DataLoader

from datasets import FacadeDataset
from metrics import ConfusionMatrixMeter
from models import build_model
from utils import load_checkpoint, read_id_list

IGNORE_INDEX = 255


def class_colors(num_classes):
    """
    One fixed RGB colour per class, so every figure uses the same palette.

    Args:
        num_classes (int): number of classes.

    Returns:
        np.ndarray: float array of shape (num_classes, 3) in 0..1.
    """
    return np.array([plt.cm.tab20(i / 20.0)[:3] for i in range(num_classes)])


def colorize(mask, colors):
    """
    Turn a class-ID mask into an RGB image; ignored pixels become black.

    Args:
        mask (np.ndarray): class IDs, 255 for ignored.
        colors (np.ndarray): palette from class_colors.

    Returns:
        np.ndarray: RGB image of shape (H, W, 3).
    """
    rgb = np.zeros(mask.shape + (3,))
    valid = mask != IGNORE_INDEX
    rgb[valid] = colors[mask[valid]]
    return rgb


@torch.no_grad()
def predict_all(model, loader, device):
    """
    Predict every image of a loader.

    Args:
        model (torch.nn.Module): network in eval mode.
        loader (DataLoader): eval loader with batch size 1.
        device (str): "cuda" or "cpu".

    Returns:
        list[np.ndarray]: the predicted class map of every image.
    """
    outputs = []
    for batch in loader:
        with torch.autocast("cuda", enabled=(device == "cuda")):
            logits = model(batch["image"].to(device))
        outputs.append(logits.float().argmax(dim=1)[0].cpu().numpy())
    return outputs


def image_miou(prediction, target, num_classes):
    """
    mIoU of a single image over the classes present in it.

    Args:
        prediction (np.ndarray): predicted class IDs.
        target (np.ndarray): ground-truth class IDs.
        num_classes (int): number of classes.

    Returns:
        float: the score.
    """
    meter = ConfusionMatrixMeter(num_classes)
    meter.update(torch.from_numpy(prediction), torch.from_numpy(target))
    return meter.mean_iou()


def load_model(path, num_classes, args, device):
    """Build the network from the command-line architecture flags and load a checkpoint."""
    model = build_model(num_classes, "resnet50", args.attention, pretrained=False,
                        strip_pooling=args.strip_pooling,
                        skip_attention=args.skip_attention).to(device)
    load_checkpoint(path, model, device=device)
    return model.eval()


def main():
    """Pick the images, run both models and draw the grid."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--supervised", required=True, help="best.pt of the supervised run")
    p.add_argument("--semi", required=True, help="best.pt of the semi-supervised run")
    p.add_argument("--semi-name", default="Semi-supervised")
    p.add_argument("--out", default="report/figures/fig_qualitative")
    p.add_argument("--better", type=int, default=3, help="images where semi improves most")
    p.add_argument("--worse", type=int, default=1, help="images where semi is worst")
    p.add_argument("--ids", nargs="*", default=None)
    p.add_argument("--attention", default="ca")
    p.add_argument("--skip-attention", action="store_true")
    p.add_argument("--strip-pooling", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    label_map = json.load(open(os.path.join(args.data, "label_map.json")))
    names = [c["name"] for c in label_map["classes"]]
    num_classes = len(names)
    colors = class_colors(num_classes)

    ids = read_id_list(os.path.join(args.splits, "test.txt"))
    dataset = FacadeDataset(args.data, ids, "eval", normalize=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    sup_pred = predict_all(load_model(args.supervised, num_classes, args, device), loader, device)
    semi_pred = predict_all(load_model(args.semi, num_classes, args, device), loader, device)
    truths = [dataset[i]["mask"].numpy() for i in range(len(ids))]

    gains = np.array([image_miou(s, t, num_classes) - image_miou(b, t, num_classes)
                      for s, b, t in zip(semi_pred, sup_pred, truths)])
    if args.ids:
        chosen = [ids.index(i) for i in args.ids]
    else:
        order = np.argsort(gains)
        chosen = list(order[::-1][:args.better]) + list(order[:args.worse])

    figure, axes = plt.subplots(len(chosen), 4, figsize=(7.2, 1.7 * len(chosen) + 0.6))
    axes = np.atleast_2d(axes)
    for column, title in enumerate(["Image", "Ground truth", "Supervised", args.semi_name]):
        axes[0, column].set_title(title, fontsize=8)
    for row, index in enumerate(chosen):
        stem = os.path.join(args.data, ids[index])
        from PIL import Image
        axes[row, 0].imshow(Image.open(stem + ".jpg").convert("RGB"))
        axes[row, 1].imshow(colorize(truths[index], colors))
        axes[row, 2].imshow(colorize(sup_pred[index], colors))
        axes[row, 3].imshow(colorize(semi_pred[index], colors))
        axes[row, 3].set_xlabel(f"{gains[index] * 100:+.1f} pts mIoU", fontsize=6)
        for axis in axes[row]:
            axis.set_xticks([]), axis.set_yticks([])
    handles = [Patch(color=colors[i], label=names[i]) for i in range(num_classes)]
    figure.legend(handles=handles, loc="lower center", ncol=6, fontsize=6, frameon=False)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    figure.savefig(args.out + ".pdf")
    figure.savefig(args.out + ".png", dpi=300)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
