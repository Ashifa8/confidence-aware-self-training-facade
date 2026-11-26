"""
utils.py

Shared helper functions used by every other script in the project:
reproducible seeding, config loading, checkpoint save/load (needed because
Kaggle sessions stop after a few hours), CSV logging and a running average.
"""

import csv
import os
import random

import numpy as np
import torch
import yaml


def set_seed(seed):
    """
    Make a run reproducible by fixing every source of randomness.

    Sets the seed for Python's random module, NumPy and PyTorch (CPU and GPU),
    and switches cuDNN to deterministic mode. Deterministic mode is slightly
    slower, but it means the same seed gives the same result, which we need
    in order to report mean and standard deviation over seeds honestly.

    Args:
        seed (int): the seed for this run (we use 0, 1 and 2).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id):
    """
    Seed one DataLoader worker process.

    Each DataLoader worker is a separate process with its own random state.
    Without this function, random augmentations would differ between two runs
    that use the same seed. Pass it as `worker_init_fn=seed_worker`.

    Args:
        worker_id (int): index of the worker (supplied by PyTorch, not used).
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed):
    """
    Create a seeded torch.Generator for a DataLoader.

    The generator controls the shuffling order. Pass it as `generator=...`
    together with `worker_init_fn=seed_worker`.

    Args:
        seed (int): the seed for this run.

    Returns:
        torch.Generator: generator seeded with `seed`.
    """
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def load_config(path):
    """
    Read a YAML config file into a dictionary.

    All hyperparameters (learning rate, batch size, image size, ...) live in
    YAML files so that no value is hard-coded inside the training scripts.

    Args:
        path (str): path to the .yaml file.

    Returns:
        dict: the settings from the file.
    """
    with open(path) as f:
        return yaml.safe_load(f)


def read_id_list(path):
    """
    Read a split file (one image ID per line) into a list.

    Args:
        path (str): path to a .txt file written by make_splits.py.

    Returns:
        list[str]: image IDs, with empty lines removed.
    """
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def save_checkpoint(path, model, optimizer, scheduler, scaler, iteration, best_miou):
    """
    Save everything needed to resume training later.

    Kaggle and Colab sessions can stop in the middle of a run, so we save the
    model, optimizer, scheduler and mixed-precision scaler together with the
    current iteration. The file is written to a temporary name first and then
    renamed, so a crash during saving cannot leave a half-written checkpoint.

    Args:
        path (str): where to save the checkpoint (.pt).
        model (torch.nn.Module): the network.
        optimizer (torch.optim.Optimizer): the optimizer.
        scheduler: learning-rate scheduler, or None.
        scaler: torch.cuda.amp.GradScaler, or None.
        iteration (int): number of training iterations completed.
        best_miou (float): best validation mIoU seen so far.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "iteration": iteration,
        "best_miou": best_miou,
    }
    tmp_path = path + ".tmp"
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, device="cpu"):
    """
    Load a checkpoint written by save_checkpoint.

    For evaluation, pass only the model. For resuming training, also pass the
    optimizer, scheduler and scaler so that they continue from the same state.

    Args:
        path (str): checkpoint file (.pt).
        model (torch.nn.Module): network to load the weights into.
        optimizer, scheduler, scaler: optional objects to restore.
        device (str): device to map the tensors to.

    Returns:
        tuple[int, float]: (iteration to resume from, best validation mIoU).
    """
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model"])
    if optimizer is not None and state["optimizer"] is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state["scheduler"] is not None:
        scheduler.load_state_dict(state["scheduler"])
    if scaler is not None and state["scaler"] is not None:
        scaler.load_state_dict(state["scaler"])
    return state["iteration"], state["best_miou"]


class CSVLogger:
    """
    Append training numbers (loss, mIoU, ...) to a CSV file, one row per call.

    The header is written only when the file does not exist yet, so a resumed
    run keeps adding rows to the same file instead of overwriting it.
    """

    def __init__(self, path, fieldnames):
        """
        Args:
            path (str): CSV file to write to.
            fieldnames (list[str]): column names, e.g. ["iteration", "loss", "val_miou"].
        """
        self.path = path
        self.fieldnames = fieldnames
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    def log(self, row):
        """
        Add one row to the CSV file.

        Args:
            row (dict): values keyed by column name.
        """
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(row)


class AverageMeter:
    """
    Keep a running average of a value, for example the training loss.
    """

    def __init__(self):
        """Start with an empty average."""
        self.sum = 0.0
        self.count = 0

    def update(self, value, n=1):
        """
        Add a new measurement.

        Args:
            value (float): the measured value (already averaged over n items).
            n (int): how many items the value was averaged over.
        """
        self.sum += value * n
        self.count += n

    @property
    def avg(self):
        """Return the average of all values added so far (0 if none)."""
        return self.sum / max(self.count, 1)
