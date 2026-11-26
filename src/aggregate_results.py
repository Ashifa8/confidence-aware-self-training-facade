"""
aggregate_results.py

Collect every finished run and turn the raw results.json files into the
tables and statistics of the paper.

Everything written here is computed from the runs on disk; nothing is typed
in by hand. For each table a .csv (to inspect) and a .tex (to paste into the
IEEE paper) are written to the report folder.

Run names encode what a run was, for example:
    ca_sup_r20_s1           supervised, coordinate attention, 20% labels, seed 1
    base_sup_r20_s1         supervised, plain DeepLabV3+
    st_fixed0.8_r20_s1      offline self-training, fixed threshold 0.8
    st_classwise0.8_r20_s1  offline self-training, class-wise threshold
    fm_classwise0.8_r20_s1  online FixMatch-style, class-wise threshold
    arch_R3-ca_r10_s0       architecture ablation
    abl_lossce_r20_s0       loss ablation
    conv_nopre-norm_r20_s0  pretraining / normalisation ablation

Statistics, per label ratio and per pair of methods:
* paired t-test and Wilcoxon test over seeds (a seed is the pairing unit);
* Cohen's d for paired samples (mean difference over its standard deviation);
* a bootstrap 95% confidence interval for the mean mIoU difference, resampling
  the TEST IMAGES (the per-image mIoU of each seed is averaged first), which
  measures how much the difference depends on which test images were drawn;
* Holm correction of the p-values within each family of comparisons.

With only three seeds the tests have little power (the smallest possible
Wilcoxon p-value is 0.25), so the paper should lead with the effect sizes and
the image-level bootstrap and present p-values as supporting evidence.
"""

import argparse
import glob
import json
import os
import re

import numpy as np
from scipy import stats

THIN_CLASSES = ["cornice", "sill", "molding", "deco", "pillar", "blind"]

METHOD_LABELS = {
    "base_sup": "Supervised (DeepLabV3+)",
    "ca_sup": "Supervised (+CA)",
    "reg_sup": "Supervised (+CA), regularised",
    "st_fixed0.7": "Self-training, fixed 0.7",
    "st_fixed0.8": "Self-training, fixed 0.8",
    "st_fixed0.9": "Self-training, fixed 0.9",
    "st_classwise0.8": "Self-training, class-wise",
    "st_reghard0.9": "Self-training, reg. teacher, fixed 0.9",
    "st_regsoft": "Self-training, reg. teacher, soft weights",
    "st_cal0.8": "Self-training, calibrated 0.8",
    "st2_cal0.8": "Self-training round 2, calibrated",
    "fm_fixed0.8": "FixMatch-style, fixed 0.8",
    "fm_classwise0.8": "FixMatch-style, class-wise",
}
METHOD_ORDER = list(METHOD_LABELS)


def parse_run(name):
    """
    Read a run's role from its folder name.

    Args:
        name (str): folder name such as "st_fixed0.8_r20_s1".

    Returns:
        dict or None: group, method id, ratio and seed; None if the folder is
        not a run this script knows about (for example "logs").
    """
    patterns = [
        ("main", r"^(base_sup|ca_sup|reg_sup)_r(\d+)_s(\d+)$", lambda m: m.group(1)),
        ("main", r"^(st2?_(?:fixed|classwise|cal)[\d.]+|st_regsoft|st_reghard[\d.]+|fm_(?:fixed|classwise)[\d.]+)_r(\d+)_s(\d+)$",
         lambda m: m.group(1)),
        ("arch", r"^arch_(.+)_r(\d+)_s(\d+)$", lambda m: m.group(1)),
        ("loss", r"^abl_loss(.+)_r(\d+)_s(\d+)$", lambda m: m.group(1)),
        ("conv", r"^conv_(.+)_r(\d+)_s(\d+)$", lambda m: m.group(1)),
    ]
    for group, pattern, method in patterns:
        match = re.match(pattern, name)
        if match:
            return {"group": group, "method": method(match),
                    "ratio": int(match.group(2)), "seed": int(match.group(3))}
    return None


def load_runs(runs_dir, extra_dirs=()):
    """
    Read every results.json under the given folders.

    Args:
        runs_dir (str): folder holding one sub-folder per run.
        extra_dirs (iterable[str]): more folders with the same layout, for
            runs made in a different Kaggle session.

    Returns:
        list[dict]: one entry per run with its parsed name and its results.
    """
    runs = []
    for folder in [runs_dir, *extra_dirs]:
        for path in sorted(glob.glob(os.path.join(folder, "*", "results.json"))):
            name = os.path.basename(os.path.dirname(path))
            info = parse_run(name)
            if info is None:
                continue
            with open(path) as f:
                info["results"] = json.load(f)
            info["name"] = name
            runs.append(info)
    return runs


def select(runs, group, method=None, ratio=None):
    """
    Filter runs and sort them by seed.

    Args:
        runs (list[dict]): output of load_runs.
        group (str): "main", "arch", "loss" or "conv".
        method (str or None): method id to keep.
        ratio (int or None): label ratio to keep.

    Returns:
        list[dict]: matching runs ordered by seed.
    """
    chosen = [r for r in runs if r["group"] == group
              and (method is None or r["method"] == method)
              and (ratio is None or r["ratio"] == ratio)]
    return sorted(chosen, key=lambda r: r["seed"])


def metric(run, key):
    """
    Pull one scalar test metric out of a run, NaN if it was not recorded.

    Args:
        run (dict): an entry of load_runs.
        key (str): "miou", "dice", "boundary_f1", "pixel_accuracy",
            "frequency_weighted_iou" or "thin_miou".

    Returns:
        float: the value.
    """
    test = run["results"]["test"]
    if key == "thin_miou":
        names = run["results"]["class_names"]
        values = [test["per_class_iou"][names.index(c)] for c in THIN_CLASSES if c in names]
        return float(np.nanmean(values)) if values else float("nan")
    return float(test.get(key, float("nan")))


def mean_std(values):
    """
    Mean and sample standard deviation, ignoring NaN.

    Args:
        values (list[float]): the samples.

    Returns:
        tuple[float, float]: mean and standard deviation (0 for one sample).
    """
    array = np.asarray(values, dtype=float)
    array = array[~np.isnan(array)]
    if array.size == 0:
        return float("nan"), float("nan")
    return float(array.mean()), float(array.std(ddof=1)) if array.size > 1 else 0.0


def holm_correction(p_values):
    """
    Holm-Bonferroni adjustment of a family of p-values.

    Args:
        p_values (list[float]): raw p-values.

    Returns:
        list[float]: adjusted p-values in the original order.
    """
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def paired_comparison(runs_a, runs_b, boot=10000, seed=0):
    """
    Compare two methods run by run over the seeds they share.

    Args:
        runs_a (list[dict]): runs of the proposed method.
        runs_b (list[dict]): runs of the reference method.
        boot (int): number of bootstrap resamples.
        seed (int): seed of the bootstrap random generator.

    Returns:
        dict or None: mean difference in mIoU, paired t and Wilcoxon p-values,
        Cohen's d and the bootstrap interval; None if fewer than two seeds
        are shared.
    """
    seeds = sorted({r["seed"] for r in runs_a} & {r["seed"] for r in runs_b})
    if len(seeds) < 2:
        return None
    a = {r["seed"]: r for r in runs_a}
    b = {r["seed"]: r for r in runs_b}
    scores_a = np.array([metric(a[s], "miou") for s in seeds])
    scores_b = np.array([metric(b[s], "miou") for s in seeds])
    diff = scores_a - scores_b

    t_p = float(stats.ttest_rel(scores_a, scores_b).pvalue) if diff.std(ddof=1) > 0 else 1.0
    try:
        w_p = float(stats.wilcoxon(scores_a, scores_b).pvalue)
    except ValueError:
        w_p = 1.0
    d = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else float("nan")

    result = {"n_seeds": len(seeds), "mean_diff": float(diff.mean()),
              "t_p": t_p, "wilcoxon_p": w_p, "cohens_d": d,
              "ci_low": float("nan"), "ci_high": float("nan"),
              "image_mean_diff": float("nan")}

    images_a = [a[s]["results"]["test"].get("per_image_miou") for s in seeds]
    images_b = [b[s]["results"]["test"].get("per_image_miou") for s in seeds]
    if all(x is not None for x in images_a + images_b):
        per_image = np.mean(images_a, axis=0) - np.mean(images_b, axis=0)
        per_image = per_image[~np.isnan(per_image)]
        # The interval belongs to the mean PER-IMAGE difference, which is not
        # the same number as the difference of the dataset-level mIoU used in
        # the seed-wise tests, so both are reported side by side.
        result["image_mean_diff"] = float(per_image.mean())
        rng = np.random.default_rng(seed)
        means = [rng.choice(per_image, per_image.size, replace=True).mean()
                 for _ in range(boot)]
        result["ci_low"], result["ci_high"] = np.percentile(means, [2.5, 97.5]).tolist()
    return result


def write_table(path_stem, header, rows, caption, label):
    """
    Write a table as CSV and as a LaTeX tabular.

    Args:
        path_stem (str): output path without extension.
        header (list[str]): column titles.
        rows (list[list[str]]): table body, already formatted as text.
        caption (str): LaTeX caption.
        label (str): LaTeX label.
    """
    os.makedirs(os.path.dirname(path_stem), exist_ok=True)
    with open(path_stem + ".csv", "w") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            f.write(",".join(c.replace(",", ";") for c in row) + "\n")
    escape = lambda s: s.replace("%", r"\%").replace("_", r"\_")
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}",
             rf"\label{{{label}}}", r"\small",
             r"\begin{tabular}{" + "l" + "c" * (len(header) - 1) + "}", r"\hline",
             " & ".join(escape(h) for h in header) + r" \\", r"\hline"]
    lines += [" & ".join(escape(c).replace("±", r"$\pm$") for c in row) + r" \\" for row in rows]
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    with open(path_stem + ".tex", "w") as f:
        f.write("\n".join(lines) + "\n")


def fmt(values, scale=100.0, digits=1):
    """Format a list of samples as 'mean±std' on a percentage scale."""
    mean, std = mean_std(values)
    return "n/a" if np.isnan(mean) else f"{mean * scale:.{digits}f}±{std * scale:.{digits}f}"


def table_main(runs, out):
    """Table 1: every method at every label ratio, all scalar metrics (Q1, Q2)."""
    keys = [("miou", "mIoU"), ("dice", "Dice"), ("boundary_f1", "BF1"),
            ("pixel_accuracy", "PixAcc"), ("frequency_weighted_iou", "FW-IoU"),
            ("thin_miou", "Thin-mIoU")]
    rows = []
    for ratio in (10, 20, 30, 100):
        for method in METHOD_ORDER:
            chosen = select(runs, "main", method, ratio)
            if chosen:
                rows.append([f"{ratio}%", METHOD_LABELS[method], str(len(chosen))]
                            + [fmt([metric(r, k) for r in chosen]) for k, _ in keys])
    write_table(os.path.join(out, "table_main"), ["Labels", "Method", "n"] + [t for _, t in keys],
                rows, "Test results (mean$\\pm$std over seeds, in \\%).", "tab:main")
    return rows


def table_stats(runs, out):
    """Table 2: paired statistics for the comparisons that answer Q2 and Q3."""
    comparisons = [
        ("ca_sup", "base_sup", "Coordinate attention vs plain"),
        ("st_fixed0.8", "ca_sup", "Self-training (fixed) vs supervised"),
        ("st_classwise0.8", "ca_sup", "Self-training (class-wise) vs supervised"),
        ("st_classwise0.8", "st_fixed0.8", "Class-wise vs fixed threshold"),
        ("reg_sup", "ca_sup", "Regularised vs plain supervised teacher"),
        ("st_regsoft", "st_fixed0.9", "Improved pipeline vs first-round self-training"),
        ("st_regsoft", "reg_sup", "Improved self-training vs its supervised teacher"),
        ("st_regsoft", "st_reghard0.9", "Soft weights vs hard 0.9 (same teacher)"),
        ("st_reghard0.9", "st_fixed0.9", "Regularised vs plain pipeline (hard 0.9)"),
        ("st_cal0.8", "st_fixed0.8", "Calibrated vs uncalibrated threshold"),
        ("st_cal0.8", "ca_sup", "Self-training (calibrated) vs supervised"),
        ("st2_cal0.8", "st_cal0.8", "Round 2 vs round 1 (calibrated)"),
        ("st2_cal0.8", "ca_sup", "Round 2 (calibrated) vs supervised"),
        ("fm_classwise0.8", "ca_sup", "FixMatch-style (class-wise) vs supervised"),
        ("fm_classwise0.8", "fm_fixed0.8", "FixMatch-style: class-wise vs fixed"),
    ]
    rows, collected = [], []
    for ratio in (10, 20, 30):
        for a, b, text in comparisons:
            result = paired_comparison(select(runs, "main", a, ratio),
                                       select(runs, "main", b, ratio))
            if result:
                collected.append((ratio, text, result))
    adjusted = holm_correction([r["t_p"] for _, _, r in collected]) if collected else []
    for (ratio, text, r), p_adj in zip(collected, adjusted):
        rows.append([f"{ratio}%", text, f"{r['mean_diff'] * 100:+.2f}",
                     f"{r['image_mean_diff'] * 100:+.2f}",
                     f"[{r['ci_low'] * 100:+.2f}; {r['ci_high'] * 100:+.2f}]",
                     f"{r['cohens_d']:.2f}", f"{r['t_p']:.3f}", f"{p_adj:.3f}",
                     f"{r['wilcoxon_p']:.3f}"])
    write_table(os.path.join(out, "table_stats"),
                ["Labels", "Comparison", "dmIoU (pts)", "dImage (pts)", "95% CI of dImage", "d", "t p", "Holm p", "Wilcoxon p"],
                rows, "Paired comparisons. dmIoU: difference of dataset-level mIoU averaged over seeds (t-test, Wilcoxon, d). dImage and its CI: mean per-image mIoU difference with bootstrap over test images.",
                "tab:stats")
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump([{"ratio": ra, "comparison": t, **r} for ra, t, r in collected], f, indent=2)
    return rows


def table_per_class(runs, out):
    """Table 3: per-class IoU of the reference and the best semi method (Q4)."""
    rows = []
    for ratio in (10, 20, 30):
        ref = select(runs, "main", "ca_sup", ratio)
        semi_methods = [m for m in METHOD_ORDER if m.startswith(("st", "fm"))
                        and select(runs, "main", m, ratio)]
        if not ref or not semi_methods:
            continue
        best = max(semi_methods, key=lambda m: np.mean(
            [metric(r, "miou") for r in select(runs, "main", m, ratio)]))
        names = ref[0]["results"]["class_names"]
        ref_iou = np.mean([r["results"]["test"]["per_class_iou"] for r in ref], axis=0)
        best_iou = np.mean([r["results"]["test"]["per_class_iou"]
                            for r in select(runs, "main", best, ratio)], axis=0)
        for i, name in enumerate(names):
            rows.append([f"{ratio}%", name, f"{ref_iou[i] * 100:.1f}",
                         f"{best_iou[i] * 100:.1f}", f"{(best_iou[i] - ref_iou[i]) * 100:+.1f}",
                         METHOD_LABELS[best]])
    write_table(os.path.join(out, "table_per_class"),
                ["Labels", "Class", "Supervised IoU", "Semi IoU", "Gain", "Semi method"],
                rows, "Per-class test IoU (\\%), mean over seeds.", "tab:perclass")
    return rows


def table_ablation(runs, out):
    """Tables 4-6: architecture, loss and pretraining/normalisation ablations."""
    specs = [("arch", "table_ablation_arch", "Architecture ablation (test, mean$\\pm$std).", "tab:arch"),
             ("loss", "table_ablation_loss", "Loss ablation (test, mean$\\pm$std).", "tab:loss"),
             ("conv", "table_ablation_recipe", "Effect of pretraining and input normalisation.", "tab:recipe")]
    for group, stem, caption, label in specs:
        rows = []
        for method in sorted({r["method"] for r in runs if r["group"] == group}):
            chosen = select(runs, group, method)
            rows.append([method, str(len(chosen))]
                        + [fmt([metric(r, k) for r in chosen])
                           for k in ("miou", "dice", "boundary_f1", "thin_miou")]
                        + [f"{np.mean([r['results']['params_inference'] for r in chosen]) / 1e6:.2f}"])
        if rows:
            write_table(os.path.join(out, stem),
                        ["Variant", "n", "mIoU", "Dice", "BF1", "Thin-mIoU", "Params (M)"],
                        rows, caption, label)


def table_pseudo(runs_dir, out):
    """Table 7: quality of the pseudo-labels at every threshold (Q3)."""
    files = sorted(glob.glob(os.path.join(runs_dir, "pseudo_r*_s*", "pseudo_stats.json")))
    by_ratio = {}
    for path in files:
        s = json.load(open(path))
        by_ratio.setdefault(s["ratio"], []).append(s)
    rows = []
    for ratio, items in sorted(by_ratio.items()):
        for kind, source in (("fixed", "fixed"), ("class-wise", "classwise")):
            for tau in sorted(items[0][source], key=float):
                if kind == "class-wise" and tau not in ("0.7", "0.8", "0.9"):
                    continue
                cov = [i[source][tau]["coverage"] for i in items]
                acc = [i[source][tau]["accuracy"] for i in items]
                rows.append([f"{ratio}%", kind, tau, fmt(cov), fmt(acc),
                             f"{np.mean([i['ece'] for i in items]):.3f}"])
    if rows:
        write_table(os.path.join(out, "table_pseudo"),
                    ["Labels", "Rule", "tau", "Coverage", "Pseudo-label acc.", "ECE"],
                    rows, "Pseudo-label coverage and accuracy by threshold (\\%).", "tab:pseudo")


def table_calibration(runs_dir, out):
    """Table: confidence calibration before and after temperature scaling."""
    rows = []
    for ratio in (10, 20, 30):
        raw, cal = [], []
        for prefix, store in (("pseudo", raw), ("pseudocal", cal)):
            for path in sorted(glob.glob(os.path.join(runs_dir, f"{prefix}_r{ratio}_s*", "pseudo_stats.json"))):
                store.append(json.load(open(path)))
        if not raw or not cal:
            continue
        for rule, source in (("uncalibrated", raw), ("calibrated", cal)):
            for tau in ("0.8", "0.9"):
                rows.append([f"{ratio}%", rule, tau,
                             fmt([s["fixed"][tau]["coverage"] for s in source]),
                             fmt([s["fixed"][tau]["accuracy"] for s in source]),
                             f"{np.mean([s['ece'] for s in source]):.3f}",
                             f"{np.mean([s.get('temperature', 1.0) for s in source]):.2f}"])
    if rows:
        write_table(os.path.join(out, "table_calibration"),
                    ["Labels", "Confidence", "tau", "Coverage", "Pseudo-label acc.", "ECE", "T"],
                    rows, "Effect of temperature scaling on the pseudo-labels (\\%).", "tab:calibration")


def table_reliability(runs, runs_dir, out):
    """
    Table: how trustworthy the teachers' pseudo-labels are, and how much each
    teacher overfits. Pairs the original teacher (pseudodiag_*, 20% labels)
    with the regularised one (pseudoreg_*).
    """
    rows = []
    for ratio in (10, 20, 30):
        for prefix, teacher, method in (("pseudodiag", "original", "ca_sup"),
                                        ("pseudoreg", "regularised", "reg_sup")):
            files = sorted(glob.glob(os.path.join(runs_dir, f"{prefix}_r{ratio}_s*", "pseudo_stats.json")))
            if not files:
                continue
            stats = [json.load(open(f)) for f in files]
            gaps = []
            for r in select(runs, "main", method, ratio):
                log = os.path.join(runs_dir, r["name"], "log.csv")
                if os.path.exists(log):
                    lines = open(log).read().strip().splitlines()
                    head = lines[0].split(",")
                    best = max((l.split(",") for l in lines[1:]),
                               key=lambda v: float(v[head.index("val_miou")]))
                    gaps.append(float(best[head.index("train_acc")]) - float(best[head.index("val_acc")]))
            auroc = {k: np.nanmean([s["auroc"][k] for s in stats if "auroc" in s])
                     for k in ("max_prob", "margin", "neg_entropy")}
            rows.append([f"{ratio}%", teacher, str(len(stats)),
                         f"{np.mean([s['ece'] for s in stats]):.3f}",
                         f"{auroc['max_prob']:.3f}", f"{auroc['margin']:.3f}", f"{auroc['neg_entropy']:.3f}",
                         fmt([s["fixed"]["0.9"]["coverage"] for s in stats]),
                         fmt([s["fixed"]["0.9"]["accuracy"] for s in stats]),
                         fmt(gaps) if gaps else "n/a"])
    if rows:
        write_table(os.path.join(out, "table_reliability"),
                    ["Labels", "Teacher", "n", "ECE", "AUROC max-prob", "AUROC margin",
                     "AUROC entropy", "Coverage@0.9", "Acc@0.9", "Train-val acc gap"],
                    rows, "Reliability of pseudo-labels and overfitting of the original and regularised teachers.",
                    "tab:reliability")


def table_complexity(path, out):
    """Table 8: parameters, GFLOPs and speed per network variant."""
    if not os.path.exists(path):
        return
    data = json.load(open(path))
    rows = [[r["variant"], f"{r['params_m']:.2f}", f"{r['gflops']:.1f}", f"{r['ms_per_image']:.1f}"]
            for r in data["rows"]]
    write_table(os.path.join(out, "table_complexity"),
                ["Variant", "Params (M)", "GFLOPs", f"ms/img ({data['device']})"],
                rows, f"Cost of each variant at {data['input_size']}$\\times${data['input_size']} input.",
                "tab:complexity")


def main():
    """Build every table and print a short summary of what was found."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True)
    parser.add_argument("--extra-runs", nargs="*", default=[],
                        help="more run folders, e.g. an attached Kaggle dataset")
    parser.add_argument("--complexity", default="complexity.json")
    parser.add_argument("--out", default="report/tables")
    args = parser.parse_args()

    runs = load_runs(args.runs, args.extra_runs)
    print(f"{len(runs)} runs loaded")
    table_main(runs, args.out)
    stat_rows = table_stats(runs, args.out)
    table_per_class(runs, args.out)
    table_ablation(runs, args.out)
    table_pseudo(args.runs, args.out)
    table_calibration(args.runs, args.out)
    table_reliability(runs, args.runs, args.out)
    table_complexity(args.complexity, args.out)

    for ratio in (10, 20, 30, 100):
        line = []
        for method in METHOD_ORDER:
            chosen = select(runs, "main", method, ratio)
            if chosen:
                line.append(f"{METHOD_LABELS[method]}: {fmt([metric(r, 'miou') for r in chosen])}")
        if line:
            print(f"[{ratio}%] " + " | ".join(line))
    print(f"{len(stat_rows)} statistical comparisons written to {args.out}")


if __name__ == "__main__":
    main()
