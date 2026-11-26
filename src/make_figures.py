"""
make_figures.py

Draw every figure of the paper from the runs on disk.

Each figure is saved twice, as a vector PDF (for the LaTeX paper) and as a
300 dpi PNG (for slides). Sizes follow the IEEE two-column format: 3.5 inches
for a one-column figure and 7.2 inches for a figure that spans both columns.

Figures and the research question each one answers:
    fig_miou_vs_ratio      Q1, Q2   mIoU against the share of labelled images
    fig_threshold          Q3       pseudo-label coverage and accuracy vs tau
    fig_reliability        Q3       how well confidence predicts correctness
    fig_pseudo_per_class   Q3, Q4   fixed vs class-wise threshold, per class
    fig_per_class          Q4       per-class IoU, supervised vs semi, and gain
    fig_confusion          Q4       normalised confusion matrices
    fig_curves_<run>       --       train/val loss, accuracy and val mIoU
    fig_ablation_arch      --       architecture ablation
    fig_ablation_recipe    --       pretraining / normalisation ablation
"""

import argparse
import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aggregate_results import (METHOD_LABELS, METHOD_ORDER, load_runs, mean_std,
                               metric, select)

ONE_COLUMN, TWO_COLUMN = 3.5, 7.2
COLORS = {
    "base_sup": "#7f7f7f", "ca_sup": "#1f77b4",
    "st_fixed0.7": "#ffbb78", "st_fixed0.8": "#ff7f0e", "st_fixed0.9": "#d62728",
    "st_cal0.8": "#17becf", "st2_cal0.8": "#e377c2",
    "reg_sup": "#17becf", "st_regsoft": "#e377c2", "st_reghard0.9": "#bcbd22",
    "st_classwise0.8": "#2ca02c", "fm_fixed0.8": "#9467bd", "fm_classwise0.8": "#8c564b",
}


def setup_style():
    """Apply one consistent, paper-sized style to every figure."""
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100,
    })


def save(figure, out, stem):
    """
    Write a figure as PDF and PNG and close it.

    Args:
        figure (matplotlib.figure.Figure): the figure.
        out (str): output folder.
        stem (str): file name without extension.
    """
    os.makedirs(out, exist_ok=True)
    figure.tight_layout()
    figure.savefig(os.path.join(out, stem + ".pdf"))
    figure.savefig(os.path.join(out, stem + ".png"), dpi=300)
    plt.close(figure)
    print("wrote", stem)


KEY_METHODS = ["base_sup", "ca_sup", "reg_sup", "st_fixed0.9", "st_classwise0.8",
               "st_regsoft", "fm_classwise0.8"]


def fig_miou_vs_ratio(runs, out):
    """Q1/Q2: mIoU against label share; the 100% result is a dashed ceiling."""
    figure, axis = plt.subplots(figsize=(ONE_COLUMN, 2.8))
    ratios = (10, 20, 30)
    for method in KEY_METHODS:
        xs, means, stds = [], [], []
        for ratio in ratios:
            chosen = select(runs, "main", method, ratio)
            if chosen:
                m, s = mean_std([metric(r, "miou") for r in chosen])
                xs.append(ratio), means.append(m * 100), stds.append(s * 100)
        if xs:
            axis.errorbar(xs, means, yerr=stds, marker="o", ms=3, capsize=2, lw=1,
                          color=COLORS[method], label=METHOD_LABELS[method])
    for method, style in (("ca_sup", "--"), ("base_sup", ":")):
        full = select(runs, "main", method, 100)
        if full:
            m, _ = mean_std([metric(r, "miou") for r in full])
            axis.axhline(m * 100, ls=style, lw=0.8, color=COLORS[method],
                         label=f"{METHOD_LABELS[method]}, 100% labels")
    axis.set_xticks(ratios)
    axis.set_xlabel("Labelled training images (%)")
    axis.set_ylabel("Test mIoU (%)")
    axis.legend(frameon=False, loc="lower right")
    save(figure, out, "fig_miou_vs_ratio")


def read_log(path):
    """
    Read a log.csv into a dict of column name to list of floats.

    Args:
        path (str): path of the CSV.

    Returns:
        dict[str, list[float]]: the columns.
    """
    columns = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            for key, value in row.items():
                columns.setdefault(key, []).append(float(value) if value not in ("", None) else np.nan)
    return columns


def fig_curves(runs_dir, out, run_name):
    """Train/validation loss and accuracy, and validation mIoU, for one run."""
    path = os.path.join(runs_dir, run_name, "log.csv")
    if not os.path.exists(path):
        print("no log for", run_name)
        return
    log = read_log(path)
    x = log["iteration"]
    figure, axes = plt.subplots(1, 3, figsize=(TWO_COLUMN, 2.2))
    axes[0].plot(x, log["loss"], label="train"), axes[0].plot(x, log["val_loss"], label="validation")
    axes[0].set(xlabel="Iteration", ylabel="Loss", title="Loss")
    axes[1].plot(x, np.array(log["train_acc"]) * 100, label="train")
    axes[1].plot(x, np.array(log["val_acc"]) * 100, label="validation")
    axes[1].set(xlabel="Iteration", ylabel="Pixel accuracy (%)", title="Accuracy")
    axes[2].plot(x, np.array(log["val_miou"]) * 100, color="#2ca02c")
    axes[2].set(xlabel="Iteration", ylabel="Validation mIoU (%)", title="Validation mIoU")
    for axis in axes[:2]:
        axis.legend(frameon=False)
    save(figure, out, f"fig_curves_{run_name}")


def fig_threshold(runs_dir, out):
    """Q3: coverage and accuracy of the pseudo-labels as the threshold rises."""
    by_ratio = {}
    for path in sorted(glob.glob(os.path.join(runs_dir, "pseudo_r*_s*", "pseudo_stats.json"))):
        s = json.load(open(path))
        by_ratio.setdefault(s["ratio"], []).append(s)
    if not by_ratio:
        return
    figure, axes = plt.subplots(1, 2, figsize=(TWO_COLUMN, 2.4))
    palette = {10: "#d62728", 20: "#ff7f0e", 30: "#1f77b4"}
    for ratio, items in sorted(by_ratio.items()):
        taus = sorted(items[0]["fixed"], key=float)
        x = [float(t) for t in taus]
        for axis, key, label in ((axes[0], "coverage", "Coverage (% of pixels kept)"),
                                 (axes[1], "accuracy", "Pseudo-label accuracy (%)")):
            y = [np.mean([i["fixed"][t][key] for i in items]) * 100 for t in taus]
            axis.plot(x, y, marker="o", ms=3, color=palette.get(ratio), label=f"fixed, {ratio}% labels")
            cw = [np.mean([i["classwise"][t][key] for i in items]) * 100 for t in ("0.7", "0.8", "0.9")]
            axis.scatter([0.7, 0.8, 0.9], cw, marker="*", s=40, color=palette.get(ratio),
                         edgecolor="black", linewidth=0.4, zorder=3,
                         label=f"class-wise, {ratio}%" if ratio == min(by_ratio) else None)
            axis.set(xlabel="Threshold $\\tau$", ylabel=label)
    axes[0].legend(frameon=False)
    save(figure, out, "fig_threshold")


def fig_reliability(runs_dir, out):
    """Q3: reliability diagram of the teacher before (solid) and after (dashed) calibration."""
    figure, axis = plt.subplots(figsize=(ONE_COLUMN, 2.6))
    axis.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfectly calibrated")
    palette = {10: "#d62728", 20: "#ff7f0e", 30: "#1f77b4"}
    for prefix, style, tag in (("pseudo", "-", "raw"), ("pseudocal", ":", "calibrated")):
        for ratio in (10, 20, 30):
            files = sorted(glob.glob(os.path.join(runs_dir, f"{prefix}_r{ratio}_s*", "pseudo_stats.json")))
            if not files:
                continue
            stats = [json.load(open(f)) for f in files]
            # Seeds may lack some bins, so bins are matched by index (tenths of
            # confidence) and averaged over the seeds that have them.
            per_bin = {}
            for s in stats:
                for entry in s["reliability"]:
                    index = min(9, int(entry["confidence"] * 10))
                    per_bin.setdefault(index, []).append((entry["confidence"], entry["accuracy"]))
            xs = [np.mean([c for c, _ in v]) for _, v in sorted(per_bin.items())]
            ys = [np.mean([a for _, a in v]) for _, v in sorted(per_bin.items())]
            axis.plot(xs, ys, style, marker="o", ms=2.5, lw=1, color=palette[ratio],
                      label=f"{ratio}% {tag}, ECE {np.mean([s['ece'] for s in stats]):.3f}")
    axis.set(xlabel="Confidence", ylabel="Accuracy", xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    axis.legend(frameon=False, fontsize=5.5)
    save(figure, out, "fig_reliability")


def fig_pseudo_per_class(runs_dir, out, ratio):
    """Q3/Q4: share of each class kept by the fixed and the class-wise rule."""
    files = sorted(glob.glob(os.path.join(runs_dir, f"pseudo_r{ratio}_s*", "pseudo_stats.json")))
    if not files:
        return
    stats = [json.load(open(f)) for f in files]
    names = stats[0]["class_names"]
    fixed = np.mean([s["fixed"]["0.8"]["per_class_coverage"] for s in stats], axis=0) * 100
    adaptive = np.mean([s["classwise"]["0.8"]["per_class_coverage"] for s in stats], axis=0) * 100
    x = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(ONE_COLUMN, 2.6))
    axis.bar(x - 0.2, fixed, 0.4, label="fixed 0.8", color="#ff7f0e")
    axis.bar(x + 0.2, adaptive, 0.4, label="class-wise", color="#2ca02c")
    axis.set_xticks(x), axis.set_xticklabels(names, rotation=60, ha="right")
    axis.set_ylabel("Pixels of the class kept (%)")
    axis.legend(frameon=False)
    save(figure, out, "fig_pseudo_per_class")


def best_semi(runs, ratio):
    """Return the method id of the semi-supervised method with the best mean mIoU."""
    candidates = [m for m in METHOD_ORDER if m.startswith(("st", "fm")) and select(runs, "main", m, ratio)]
    if not candidates:
        return None
    return max(candidates, key=lambda m: np.mean([metric(r, "miou") for r in select(runs, "main", m, ratio)]))


def fig_per_class(runs, out, ratio):
    """Q4: per-class IoU of supervised and semi-supervised, with the gain on top."""
    ref = select(runs, "main", "ca_sup", ratio)
    method = best_semi(runs, ratio)
    if not ref or method is None:
        return
    semi = select(runs, "main", method, ratio)
    names = ref[0]["results"]["class_names"]
    iou_ref = np.array([r["results"]["test"]["per_class_iou"] for r in ref]) * 100
    iou_semi = np.array([r["results"]["test"]["per_class_iou"] for r in semi]) * 100
    x = np.arange(len(names))
    figure, axes = plt.subplots(2, 1, figsize=(TWO_COLUMN, 3.8), sharex=True,
                                gridspec_kw={"height_ratios": [2, 1]})
    axes[0].bar(x - 0.2, np.nanmean(iou_ref, 0), 0.4, yerr=np.nanstd(iou_ref, 0), capsize=1.5,
                label="Supervised (+CA)", color=COLORS["ca_sup"])
    axes[0].bar(x + 0.2, np.nanmean(iou_semi, 0), 0.4, yerr=np.nanstd(iou_semi, 0), capsize=1.5,
                label=METHOD_LABELS[method], color=COLORS[method])
    axes[0].set_ylabel("IoU (%)"), axes[0].legend(frameon=False)
    gain = np.nanmean(iou_semi, 0) - np.nanmean(iou_ref, 0)
    axes[1].bar(x, gain, color=np.where(gain >= 0, "#2ca02c", "#d62728"))
    axes[1].axhline(0, color="black", lw=0.6)
    axes[1].set_ylabel("Gain (pts)")
    axes[1].set_xticks(x), axes[1].set_xticklabels(names, rotation=30, ha="right")
    save(figure, out, f"fig_per_class_r{ratio}")


def fig_confusion(runs, out, ratio):
    """Q4: row-normalised confusion matrices of supervised and semi-supervised."""
    ref = select(runs, "main", "ca_sup", ratio)
    method = best_semi(runs, ratio)
    if not ref or method is None:
        return
    semi = select(runs, "main", method, ratio)
    names = ref[0]["results"]["class_names"]
    figure, axes = plt.subplots(1, 2, figsize=(TWO_COLUMN, 3.4))
    for axis, group, title in ((axes[0], ref, "Supervised (+CA)"), (axes[1], semi, METHOD_LABELS[method])):
        matrix = np.nanmean([r["results"]["test"]["confusion_normalized"] for r in group], axis=0)
        axis.grid(False)
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        axis.set_xticks(range(len(names))), axis.set_xticklabels(names, rotation=60, ha="right")
        axis.set_yticks(range(len(names))), axis.set_yticklabels(names)
        axis.set(title=title, xlabel="Predicted", ylabel="True")
        for i in range(len(names)):
            for j in range(len(names)):
                if matrix[i, j] >= 0.05:
                    axis.text(j, i, f"{matrix[i, j] * 100:.0f}", ha="center", va="center", fontsize=5,
                              color="white" if matrix[i, j] > 0.5 else "black")
    figure.colorbar(image, ax=axes, shrink=0.8)
    os.makedirs(out, exist_ok=True)
    figure.savefig(os.path.join(out, f"fig_confusion_r{ratio}.pdf"), bbox_inches="tight")
    figure.savefig(os.path.join(out, f"fig_confusion_r{ratio}.png"), dpi=300, bbox_inches="tight")
    plt.close(figure)
    print("wrote", f"fig_confusion_r{ratio}")


def fig_ablation(runs, out, group, stem, title):
    """Bar chart of mIoU (with std over seeds) for an ablation group."""
    methods = sorted({r["method"] for r in runs if r["group"] == group})
    if not methods:
        return
    means, stds = [], []
    for method in methods:
        m, s = mean_std([metric(r, "miou") for r in select(runs, group, method)])
        means.append(m * 100), stds.append(s * 100)
    figure, axis = plt.subplots(figsize=(ONE_COLUMN, 2.6))
    axis.barh(range(len(methods)), means, xerr=stds, capsize=2, color="#1f77b4")
    axis.set_yticks(range(len(methods))), axis.set_yticklabels(methods)
    axis.set_xlabel("Test mIoU (%)"), axis.set_title(title)
    axis.set_xlim(max(0, min(means) - 8), max(means) + 4)
    axis.invert_yaxis()
    save(figure, out, stem)


def main():
    """Draw every figure that the available runs allow."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True)
    parser.add_argument("--extra-runs", nargs="*", default=[])
    parser.add_argument("--out", default="report/figures")
    parser.add_argument("--ratio", type=int, default=20, help="ratio for per-class and confusion figures")
    parser.add_argument("--curve-runs", nargs="*",
                        default=["ca_sup_r20_s0", "reg_sup_r20_s0", "st_classwise0.8_r20_s0",
                                 "st_regsoft_r20_s0", "fm_classwise0.8_r20_s0"])
    args = parser.parse_args()

    setup_style()
    runs = load_runs(args.runs, args.extra_runs)
    print(f"{len(runs)} runs loaded")
    fig_miou_vs_ratio(runs, args.out)
    for name in args.curve_runs:
        fig_curves(args.runs, args.out, name)
    fig_threshold(args.runs, args.out)
    fig_reliability(args.runs, args.out)
    fig_pseudo_per_class(args.runs, args.out, args.ratio)
    fig_per_class(runs, args.out, args.ratio)
    fig_confusion(runs, args.out, args.ratio)
    fig_ablation(runs, args.out, "arch", "fig_ablation_arch", "Architecture ablation")
    fig_ablation(runs, args.out, "conv", "fig_ablation_recipe", "Pretraining and normalisation")


if __name__ == "__main__":
    main()
