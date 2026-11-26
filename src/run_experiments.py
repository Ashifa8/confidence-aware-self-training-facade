"""
run_experiments.py

Launch a whole group of training runs one after another.

A Kaggle session stops after a fixed number of hours, so a group of runs will
usually be interrupted part way. This script is built around that: before
starting a run it checks whether that run already produced a results.json,
and if so it skips it. Re-running the same command after a session ends
therefore picks up where it stopped instead of repeating finished work. Each
individual run is also started with --resume, so a run that was interrupted
in the middle continues from its last checkpoint rather than from zero.

Groups available:

* `supervised`  the 4 label ratios times the seeds (research question 1)
* `arch`        the architecture ablation: baseline, each facade-aware
                component alone, combinations and the full model
* `attention`   none/se/scse/cbam at 20 percent (ablation)
* `loss`        cross-entropy only, +Dice, +Dice with no class weights
* `convergence` pretraining and input normalisation on and off

Usage:
    python run_experiments.py --data <prepared> --splits <splits> \
        --out runs --group supervised --seeds 0 1 2 3 4

    python run_experiments.py ... --dry-run     # only print the commands
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import time


def run_name(**parts):
    """
    Build a folder name that records what the run was.

    Keeping the settings in the name means the aggregation script can read a
    run's configuration from its folder, and a half-finished experiment is
    still readable weeks later.

    Args:
        **parts: short key/value pairs, e.g. ratio=10, seed=0.

    Returns:
        str: the folder name, e.g. "sup_r10_s0_attnone".
    """
    return "_".join(f"{key}{value}" for key, value in parts.items())


def is_finished(run_dir):
    """
    Decide whether a run already completed.

    A run counts as finished only when results.json exists and can be parsed,
    because that file is written as the very last step of training.

    Args:
        run_dir (str): the run's output folder.

    Returns:
        bool: True if the run is done and should be skipped.
    """
    path = os.path.join(run_dir, "results.json")
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            json.load(f)
        return True
    except (json.JSONDecodeError, OSError):
        return False


def final_arch_flags(args):
    """
    Turn the architecture chosen on the command line into training flags.

    Every group except the architecture ablation trains one fixed network.
    Once the ablation has decided which components to keep, the same flags
    are passed here so that all later runs use that final architecture.

    Args:
        args: parsed command line.

    Returns:
        list[str]: flags for train_supervised.py.
    """
    flags = ["--attention", args.attention]
    if args.skip_attention:
        flags.append("--skip-attention")
    if args.strip_pooling:
        flags.append("--strip-pooling")
    if args.boundary_weight > 0:
        flags += ["--boundary-weight", str(args.boundary_weight)]
    return flags


def build_arch_jobs(args):
    """
    The architecture ablation: add the facade-aware components one at a time.

    Rows, all at the same label ratio and training length:

    * R0 base        plain DeepLabV3+
    * R1 se          classical squeeze-and-excitation, as a control
    * R2 sp          strip-pooling ASPP branch only
    * R3 ca          coordinate attention on skip and decoder only
    * R4 bh          boundary head only
    * R5 sp+ca       the two context components together
    * R6 full        strip pooling + coordinate attention + boundary head
    * R7 full-se     the full model with SE in place of coordinate attention,
                     which tests whether the direction-aware part of the
                     attention is what helps, or just having attention at all

    Args:
        args: parsed command line.

    Returns:
        list[tuple[str, list[str]]]: (run name, extra arguments) per job.
    """
    bw = str(args.ablation_boundary_weight)
    rows = [
        ("R0-base", ["--attention", "none"]),
        ("R1-se", ["--attention", "se"]),
        ("R2-sp", ["--attention", "none", "--strip-pooling"]),
        ("R3-ca", ["--attention", "ca", "--skip-attention"]),
        ("R4-bh", ["--attention", "none", "--boundary-weight", bw]),
        ("R5-sp-ca", ["--attention", "ca", "--skip-attention", "--strip-pooling"]),
        ("R6-full", ["--attention", "ca", "--skip-attention", "--strip-pooling",
                     "--boundary-weight", bw]),
        ("R7-full-se", ["--attention", "se", "--skip-attention", "--strip-pooling",
                        "--boundary-weight", bw]),
    ]
    jobs = []
    # Seeds in the outer loop: after the first seed every row has one result,
    # so an interrupted session still leaves a complete (if noisy) table.
    for seed in args.seeds:
        for tag, extra in rows:
            name = run_name(arch_=tag, r=args.arch_ratio, s=seed)
            jobs.append((name, ["--ratio", str(args.arch_ratio), "--seed", str(seed)] + extra))
    return jobs


def build_supervised_jobs(args):
    """
    One job per label ratio and seed.

    At 100 percent every seed sees the same labelled images, so the seed only
    changes the initialisation and the augmentation order. Those runs are
    still repeated, because the spread between them is what tells the reader
    how much of a difference in the table is real.

    Args:
        args: parsed command line.

    Returns:
        list[tuple[str, list[str]]]: (run name, extra arguments) per job.
    """
    jobs = []
    for ratio, seed in itertools.product(args.ratios, args.seeds):
        name = run_name(sup_r=ratio, s=seed)
        jobs.append((name, ["--ratio", str(ratio), "--seed", str(seed)]
                     + final_arch_flags(args)))
    return jobs


def build_attention_jobs(args):
    """
    One job per attention module, at a single label ratio.

    The ablation is run at one ratio only (20 percent by default) because the
    point is to compare the modules with each other, not to repeat the whole
    label-ratio study four times.

    Args:
        args: parsed command line.

    Returns:
        list[tuple[str, list[str]]]: (run name, extra arguments) per job.
    """
    jobs = []
    for attention, seed in itertools.product(["none", "se", "scse", "cbam"], args.seeds):
        name = run_name(abl_att=attention, r=args.ablation_ratio, s=seed)
        jobs.append((name, ["--ratio", str(args.ablation_ratio), "--seed", str(seed),
                            "--attention", attention]))
    return jobs


def build_loss_jobs(args):
    """
    Compare loss settings at a single label ratio.

    Three settings are covered: cross-entropy alone, cross-entropy plus Dice,
    and cross-entropy plus Dice with the class weights switched off. The last
    one separates the effect of the Dice term from the effect of weighting,
    which otherwise get credited to each other.

    Args:
        args: parsed command line.

    Returns:
        list[tuple[str, list[str]]]: (run name, extra arguments) per job.
    """
    settings = [
        ("ce", ["--dice-weight", "0"]),
        ("cedice", ["--dice-weight", "0.5"]),
        ("cedice-noweight", ["--dice-weight", "0.5", "--class-weighting", "none"]),
    ]
    jobs = []
    for (tag, extra), seed in itertools.product(settings, args.seeds):
        name = run_name(abl_loss=tag, r=args.ablation_ratio, s=seed)
        jobs.append((name, ["--ratio", str(args.ablation_ratio), "--seed", str(seed)]
                     + final_arch_flags(args) + extra))
    return jobs


def build_convergence_jobs(args):
    """
    Switch pretraining and input normalisation on and off.

    These four runs answer, with this project's own numbers, the common claim
    that normalising the input makes a model reach in 30 epochs what would
    otherwise take 60 or 70. The validation curves in log.csv are what the
    figure is drawn from, so these runs evaluate more often than the others.

    Args:
        args: parsed command line.

    Returns:
        list[tuple[str, list[str]]]: (run name, extra arguments) per job.
    """
    settings = [
        ("pre-norm", []),
        ("pre-nonorm", ["--no-normalize"]),
        ("nopre-norm", ["--no-pretrain"]),
        ("nopre-nonorm", ["--no-pretrain", "--no-normalize"]),
    ]
    jobs = []
    for tag, extra in settings:
        name = run_name(conv_=tag, r=args.ablation_ratio, s=args.seeds[0])
        jobs.append((name, ["--ratio", str(args.ablation_ratio),
                            "--seed", str(args.seeds[0]),
                            "--eval-every", str(args.convergence_eval_every)]
                     + final_arch_flags(args) + extra))
    return jobs


BUILDERS = {
    "arch": build_arch_jobs,
    "supervised": build_supervised_jobs,
    "attention": build_attention_jobs,
    "loss": build_loss_jobs,
    "convergence": build_convergence_jobs,
}


def parse_args():
    """Read the command line into a namespace."""
    parser = argparse.ArgumentParser(description="Run a group of experiments.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--out", required=True, help="parent folder for all runs")
    parser.add_argument("--group", required=True, choices=sorted(BUILDERS))

    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--ratios", type=int, nargs="+", default=[10, 20, 30, 100])
    parser.add_argument("--ablation-ratio", type=int, default=20,
                        help="label ratio used by the ablation groups")
    parser.add_argument("--arch-ratio", type=int, default=10,
                        help="label ratio used by the architecture ablation")
    parser.add_argument("--ablation-boundary-weight", type=float, default=1.0,
                        help="boundary loss weight in the architecture ablation rows")

    # The final architecture, used by every group except "arch" and "attention".
    parser.add_argument("--attention", default="none",
                        choices=["none", "se", "scse", "cbam", "ca"])
    parser.add_argument("--skip-attention", action="store_true")
    parser.add_argument("--strip-pooling", action="store_true")
    parser.add_argument("--boundary-weight", type=float, default=0.0)
    parser.add_argument("--tag", default="",
                        help="text added to run names, e.g. 'dba', to keep the "
                             "runs of two architectures apart")

    parser.add_argument("--iters", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--convergence-eval-every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)

    parser.add_argument("--shard", default="0/1",
                        help="'i/n': run only every n-th job, starting at job i. "
                             "Two processes started with 0/2 and 1/2 split the "
                             "queue between them, one per GPU, with no overlap.")
    parser.add_argument("--time-budget", type=float, default=None,
                        help="stop starting new runs after this many hours")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the commands without running them")
    return parser.parse_args()


def main():
    """Run every job of the chosen group, skipping the ones already done."""
    args = parse_args()
    jobs = BUILDERS[args.group](args)

    # Sharding lets two processes share one queue. Kaggle's "T4 x2" session
    # has two GPUs but counts as one session for the weekly quota, so two
    # shards, each pinned to its own GPU with CUDA_VISIBLE_DEVICES, finish the
    # same queue in about half the quota hours.
    shard_index, shard_count = (int(v) for v in args.shard.split("/"))
    if not (0 <= shard_index < shard_count):
        raise SystemExit(f"--shard must look like i/n with 0 <= i < n, got {args.shard}")
    jobs = jobs[shard_index::shard_count]
    os.makedirs(args.out, exist_ok=True)

    print(f"group '{args.group}': {len(jobs)} runs planned (shard {args.shard})")
    started = time.time()
    completed, skipped, failed = 0, 0, []

    for index, (name, extra) in enumerate(jobs, start=1):
        if args.tag:
            name = f"{args.tag}_{name}"
        run_dir = os.path.join(args.out, name)
        if is_finished(run_dir):
            skipped += 1
            print(f"[{index}/{len(jobs)}] skip {name} (already finished)")
            continue

        if args.time_budget is not None:
            hours_used = (time.time() - started) / 3600
            if hours_used >= args.time_budget:
                print(f"\ntime budget of {args.time_budget} h reached; "
                      f"{len(jobs) - index + 1} runs left. Re-run this command to continue.")
                break

        command = [
            sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "train_supervised.py"),
            "--data", args.data, "--splits", args.splits, "--out", run_dir,
            "--iters", str(args.iters), "--batch-size", str(args.batch_size),
            "--crop-size", str(args.crop_size), "--lr", str(args.lr),
            "--eval-every", str(args.eval_every), "--workers", str(args.workers),
            "--resume",
        ] + extra

        print(f"\n[{index}/{len(jobs)}] {name}")
        if args.dry_run:
            print("  " + " ".join(command))
            continue

        result = subprocess.run(command)
        if result.returncode == 0:
            completed += 1
        else:
            failed.append(name)
            print(f"  FAILED (exit code {result.returncode})")

    print(f"\ndone: {completed} completed, {skipped} skipped, {len(failed)} failed "
          f"in {(time.time() - started) / 3600:.1f} h")
    if failed:
        print("failed runs:", ", ".join(failed))


if __name__ == "__main__":
    main()
