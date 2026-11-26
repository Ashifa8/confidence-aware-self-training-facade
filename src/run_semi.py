"""
run_semi.py

Run the whole semi-supervised study in one go: for every label ratio and seed
it generates pseudo-labels from the matching supervised model, trains the
offline self-training students at several thresholds, and trains the online
FixMatch-style students. Finished runs are skipped, so the script can be
restarted after a session ends. `--shard i/n` splits the work between GPUs.
"""

import argparse
import os
import subprocess
import sys
import time


def run(command, log_path):
    """
    Run a command, appending its output to a log file.

    Args:
        command (list[str]): the command line.
        log_path (str): file that receives stdout and stderr.

    Returns:
        int: the process exit code.
    """
    with open(log_path, "a") as log:
        return subprocess.call(command, stdout=log, stderr=subprocess.STDOUT)


def free_checkpoints(run_dir, name, seed):
    """
    Delete checkpoints that are no longer needed, to stay inside Kaggle's disk limit.

    last.pt is only useful for resuming an unfinished run, so it always goes.
    best.pt is kept only for seed 0 of the three methods the qualitative
    figure compares; every other run is reduced to its results and log.

    Args:
        run_dir (str): folder of the finished run.
        name (str): run name.
        seed (int): seed of the run.
    """
    last = os.path.join(run_dir, "last.pt")
    if os.path.exists(last):
        os.remove(last)
    keep = seed == 0 and name.split("_r")[0] in ("st_classwise0.8", "st_fixed0.8", "fm_classwise0.8")
    best = os.path.join(run_dir, "best.pt")
    if not keep and os.path.exists(best):
        os.remove(best)


def main():
    """Build the list of jobs, keep this shard's share and run them."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--runs", required=True, help="folder with ca_sup_* runs; results go here too")
    p.add_argument("--ratios", type=int, nargs="+", default=[10, 20, 30])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--taus", type=float, nargs="+", default=[0.7, 0.8, 0.9])
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--online", action="store_true", help="also run the FixMatch-style students")
    p.add_argument("--shard", default="0/1")
    a = p.parse_args()
    index, count = map(int, a.shard.split("/"))
    arch = ["--attention", "ca", "--skip-attention"]
    common = ["--data", a.data, "--splits", a.splits, "--iters", str(a.iters)]

    jobs = []
    for seed in a.seeds:
        for ratio in a.ratios:
            teacher = os.path.join(a.runs, f"ca_sup_r{ratio}_s{seed}")
            pseudo = os.path.join(a.runs, f"pseudo_r{ratio}_s{seed}")
            jobs.append(("gen", ratio, seed, pseudo, [
                sys.executable, "generate_pseudo_labels.py", "--data", a.data,
                "--splits", a.splits, "--checkpoint", os.path.join(teacher, "best.pt"),
                "--out", pseudo, "--ratio", str(ratio), "--seed", str(seed)] + arch,
                os.path.join(pseudo, "pseudo_stats.json")))
            for tau in a.taus:
                for kind in ("fixed", "classwise"):
                    if kind == "classwise" and tau != 0.8:
                        continue
                    name = f"st_{kind}{tau}_r{ratio}_s{seed}"
                    out = os.path.join(a.runs, name)
                    jobs.append(("train", ratio, seed, name, [
                        sys.executable, "train_semi.py", "--out", out, "--ratio", str(ratio),
                        "--seed", str(seed), "--mode", "offline_st", "--threshold", kind,
                        "--tau", str(tau), "--pseudo-dir", pseudo, "--resume"] + common + arch,
                        os.path.join(out, "results.json")))
            if a.online:
                for kind in ("fixed", "classwise"):
                    name = f"fm_{kind}0.8_r{ratio}_s{seed}"
                    out = os.path.join(a.runs, name)
                    jobs.append(("train", ratio, seed, name, [
                        sys.executable, "train_semi.py", "--out", out, "--ratio", str(ratio),
                        "--seed", str(seed), "--mode", "fixmatch", "--threshold", kind,
                        "--tau", "0.8", "--init", os.path.join(teacher, "best.pt"),
                        "--resume"] + common + arch,
                        os.path.join(out, "results.json")))

    for number, (kind, ratio, seed, name, command, done_marker) in enumerate(jobs):
        # Every job, generation included, belongs to exactly one shard.
        if number % count != index:
            continue
        if os.path.exists(done_marker):
            continue
        if "--pseudo-dir" in command:
            stats = os.path.join(command[command.index("--pseudo-dir") + 1],
                                 "pseudo_stats.json")
            waited = 0
            while not os.path.exists(stats) and waited < 1800:
                time.sleep(20)
                waited += 20
        os.makedirs(os.path.join(a.runs, "logs"), exist_ok=True)
        print(f"[{number + 1}/{len(jobs)}] {name}", flush=True)
        code = run(command, os.path.join(a.runs, "logs", f"{name}.txt"))
        if kind == "train" and os.path.exists(done_marker):
            free_checkpoints(os.path.dirname(done_marker), name, seed)
        if code != 0:
            print(f"  FAILED ({code}), see logs/{name}.txt", flush=True)


if __name__ == "__main__":
    main()
