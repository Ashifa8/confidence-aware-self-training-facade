"""
run_regularized.py

Improvement round of the project, built on two observations from the first
round of experiments:

* Overfitting: with 85 labelled images the supervised teacher reached 94
  percent training accuracy against 73 percent on validation, and its
  validation loss rose while the training loss fell.
* Overconfidence: the teacher's confidence separated correct from wrong
  pseudo-labels poorly (ECE 0.15-0.20), so every confidence threshold
  selected nearly the same pixels and gave the same mIoU.

For every label ratio and seed the script runs one chain:

1. diagnosis (20% labels only): re-score the pseudo-labels of the ORIGINAL
   teacher and record how well max probability, margin and entropy separate
   correct from wrong pixels (AUROC). If the original teacher's checkpoint is
   missing it is first retrained with the first-round settings.
2. "reg_sup": a regularised supervised teacher - EMA weights, early stopping
   (1500 iterations, evaluation every 250), margin-based label smoothing
   (MbLS, Medical Image Analysis 2023) and random-intensity augmentation of
   the labelled images (AugSeg, CVPR 2023).
3. pseudo-labels from that teacher ("pseudoreg").
4. "st_regsoft": a student trained on them with confidence-weighted loss
   instead of a hard threshold (CW-BASS, IJCNN 2025; SoftMatch, ICLR 2023),
   with the same regularisation.
5. (20% labels only) "st_reghard0.9": the same student with a hard 0.9
   threshold, which separates the effect of soft weighting from the effect of
   the better teacher.

Chains are ordered seed by seed, so if the session runs out of time the
completed seeds are still a usable result. Each chain stays on one GPU
(--shard i/n), finished jobs are skipped and unfinished trainings resume.
"""

import argparse
import os
import subprocess
import sys


def run(command, log_path):
    """
    Run a command, appending its output to a log file.

    Args:
        command (list[str]): the command line.
        log_path (str): file that receives stdout and stderr.

    Returns:
        int: the exit code.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as log:
        return subprocess.call(command, stdout=log, stderr=subprocess.STDOUT)


def build_chain(a, ratio, seed):
    """
    List the jobs of one (ratio, seed) chain.

    Args:
        a (argparse.Namespace): parsed command line.
        ratio (int): label percentage.
        seed (int): experiment seed.

    Returns:
        list[tuple[str, str, list[str]]]: (name, file that marks it done,
        command) for every job, in the order they must run.
    """
    tag = f"r{ratio}_s{seed}"
    runs = a.runs
    arch = ["--attention", "ca", "--skip-attention"]
    regularise = ["--margin-weight", "0.1", "--margin", "10", "--photometric"]
    common = ["--data", a.data, "--splits", a.splits, "--ratio", str(ratio), "--seed", str(seed)]
    sup_extra = a.extra_sup.split()
    semi_extra = a.extra_semi.split()
    jobs = []

    if ratio == 20:
        # The diagnosis needs the ORIGINAL teacher. When its checkpoint is not
        # available (for example in a fresh Kaggle account), it is retrained
        # with exactly the first-round settings under a separate name, so its
        # results never mix with the first-round table.
        original = os.path.join(runs, f"ca_sup_{tag}", "best.pt")
        if not os.path.exists(original):
            original = os.path.join(runs, f"diagteacher_{tag}", "best.pt")
            jobs.append(("diag_teacher", os.path.join(runs, f"diagteacher_{tag}", "results.json"), [
                sys.executable, "train_supervised.py", *common,
                "--out", os.path.join(runs, f"diagteacher_{tag}"),
                "--iters", "3000", "--eval-every", "400", "--resume"] + arch + sup_extra))
        jobs.append(("diagnosis", os.path.join(runs, f"pseudodiag_{tag}", "pseudo_stats.json"), [
            sys.executable, "generate_pseudo_labels.py", *common,
            "--checkpoint", original,
            "--out", os.path.join(runs, f"pseudodiag_{tag}")] + arch))

    jobs.append(("teacher", os.path.join(runs, f"reg_sup_{tag}", "results.json"), [
        sys.executable, "train_supervised.py", *common,
        "--out", os.path.join(runs, f"reg_sup_{tag}"),
        "--iters", str(a.teacher_iters), "--eval-every", "250",
        "--ema-decay", str(a.ema), "--resume"] + regularise + arch + sup_extra))

    jobs.append(("pseudo", os.path.join(runs, f"pseudoreg_{tag}", "pseudo_stats.json"), [
        sys.executable, "generate_pseudo_labels.py", *common,
        "--checkpoint", os.path.join(runs, f"reg_sup_{tag}", "best.pt"),
        "--out", os.path.join(runs, f"pseudoreg_{tag}")] + arch))

    students = [("st_regsoft", ["--soft-weight", "--tau", "0.5"])]
    if ratio == 20:
        students.append(("st_reghard0.9", ["--threshold", "fixed", "--tau", "0.9"]))
    for name, options in students:
        jobs.append((name, os.path.join(runs, f"{name}_{tag}", "results.json"), [
            sys.executable, "train_semi.py", *common,
            "--out", os.path.join(runs, f"{name}_{tag}"), "--mode", "offline_st",
            "--pseudo-dir", os.path.join(runs, f"pseudoreg_{tag}"),
            "--iters", str(a.student_iters), "--eval-every", "250",
            "--eval-ema", str(a.ema), "--resume"] + options + regularise + arch + semi_extra))
    return jobs


def main():
    """Build the chains, keep this shard's share and run each chain in order."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--runs", required=True)
    p.add_argument("--ratios", type=int, nargs="+", default=[20, 10, 30])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--teacher-iters", type=int, default=1500)
    p.add_argument("--student-iters", type=int, default=3000)
    p.add_argument("--ema", type=float, default=0.995)
    p.add_argument("--extra-sup", default="", help="extra arguments for train_supervised.py (tests)")
    p.add_argument("--extra-semi", default="", help="extra arguments for train_semi.py (tests)")
    p.add_argument("--shard", default="0/1")
    a = p.parse_args()
    index, count = map(int, a.shard.split("/"))

    chains = [(r, s) for s in a.seeds for r in a.ratios]
    for number, (ratio, seed) in enumerate(chains):
        if number % count != index:
            continue
        tag = f"r{ratio}_s{seed}"
        for name, marker, command in build_chain(a, ratio, seed):
            if os.path.exists(marker):
                continue
            print(f"[{number + 1}/{len(chains)}] {tag} {name}", flush=True)
            code = run(command, os.path.join(a.runs, "logs", f"reg_{tag}_{name}.txt"))
            if code != 0 or not os.path.exists(marker):
                print(f"  FAILED ({code}); chain {tag} stopped, see logs/reg_{tag}_{name}.txt",
                      flush=True)
                break


if __name__ == "__main__":
    main()
