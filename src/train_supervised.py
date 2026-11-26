"""
train_supervised.py

Train one supervised segmentation model on a given share of the labels.

This script produces every number for research question 1, "how far does
performance fall as labels are removed", and it also provides the starting
checkpoint that the pseudo-labelling stage needs.

Two decisions here are worth stating in the paper:

* Training length is counted in iterations, not epochs. One epoch over 42
  labelled images is nothing like one epoch over 424, so comparing by epochs
  would give the 10 percent setting far less training than the full one and
  the comparison would be meaningless. Oliver et al. (NeurIPS 2018) make the
  same point about semi-supervised evaluation: the budget has to be equal.
* The model used for testing is the one with the best validation mIoU, not
  the last one. With 42 labelled images the last checkpoint is usually
  overfitted.

Example:
    python train_supervised.py \
        --data /kaggle/working/prepared \
        --ratio 10 --seed 0 --out runs/sup_10_s0
"""

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import FacadeDataset
from losses import CombinedLoss, boundary_loss, compute_class_weights, margin_penalty
from metrics import BoundaryF1Meter, ConfusionMatrixMeter
from models import build_model, count_parameters, param_groups
from modules import boundary_targets
from utils import (AverageMeter, CSVLogger, load_checkpoint, make_generator,
                   read_id_list, save_checkpoint, seed_worker, set_seed)


def build_scheduler(optimizer, total_iterations, warmup_fraction=0.05):
    """
    Linear warmup followed by cosine decay, as a multiplier on the base rate.

    The warmup stops the randomly initialised decoder from wrecking the
    pretrained encoder in the first few steps, and cosine decay lets the model
    settle at the end. The same schedule was used by Duran et al. on this
    dataset, which makes the baseline comparable.

    Args:
        optimizer (torch.optim.Optimizer): the optimizer to schedule.
        total_iterations (int): length of the whole run.
        warmup_fraction (float): share of the run spent warming up.

    Returns:
        torch.optim.lr_scheduler.LambdaLR: the scheduler.
    """
    warmup_iterations = max(1, int(total_iterations * warmup_fraction))

    def factor(step):
        if step < warmup_iterations:
            return (step + 1) / warmup_iterations
        progress = (step - warmup_iterations) / max(1, total_iterations - warmup_iterations)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def infinite_loader(loader):
    """
    Yield batches forever by restarting the loader when it runs out.

    Training is driven by an iteration count, so the loop needs a stream of
    batches rather than a fixed number of epochs.

    Args:
        loader (DataLoader): the loader to repeat.

    Yields:
        dict: one batch.
    """
    while True:
        for batch in loader:
            yield batch


@torch.no_grad()
def update_ema(ema_model, model, decay):
    """
    Move an exponential-moving-average copy of the weights towards the model.

    Evaluating the averaged weights instead of the raw ones smooths out the
    last noisy updates and is a cheap guard against overfitting on a small
    labelled set (mean-teacher practice, as used by AugSeg, CVPR 2023).
    Parameters are averaged; buffers such as batch-norm statistics are copied.

    Args:
        ema_model (torch.nn.Module): the averaged copy, updated in place.
        model (torch.nn.Module): the trained model.
        decay (float): weight kept from the average, e.g. 0.995.
    """
    for e, m in zip(ema_model.parameters(), model.parameters()):
        e.mul_(decay).add_(m.detach(), alpha=1.0 - decay)
    for e, m in zip(ema_model.buffers(), model.buffers()):
        e.copy_(m)


@torch.no_grad()
def batch_pixel_accuracy(logits, targets, ignore_index=255):
    """
    Pixel accuracy of one training batch, ignoring padded pixels.

    Args:
        logits (torch.Tensor): model output, (N, C, H, W).
        targets (torch.Tensor): class IDs, (N, H, W), 255 for ignored.
        ignore_index (int): label value to leave out.

    Returns:
        float: fraction of labelled pixels classified correctly.
    """
    valid = targets != ignore_index
    correct = (logits.argmax(dim=1) == targets) & valid
    return (correct.sum().float() / valid.sum().clamp_min(1)).item()


@torch.no_grad()
def evaluate(model, loader, num_classes, device, with_boundary=False,
             boundary_tolerance=2, criterion=None):
    """
    Run the model over a split and collect the metrics.

    Boundary F1 is slow because it needs a distance transform per class per
    image, so it is computed only when asked for: during training the script
    checks validation mIoU alone, and the boundary score is measured once at
    the end on the test set.

    Args:
        model (torch.nn.Module): the network, already on `device`.
        loader (DataLoader): loader in "eval" mode, batch size 1.
        num_classes (int): number of classes.
        device (str): "cuda" or "cpu".
        with_boundary (bool): also compute boundary F1.
        boundary_tolerance (int): slack in pixels for the boundary score.
        criterion (callable or None): if given, the mean loss over the split
            is returned under "loss". Used on the validation set so that
            training and validation loss can be plotted together.

    Returns:
        dict: mIoU, Dice, pixel accuracy, per-class IoU and Dice, the
        normalised confusion matrix and, if asked, the boundary scores.
    """
    model.eval()
    confusion = ConfusionMatrixMeter(num_classes)
    boundary = BoundaryF1Meter(num_classes, boundary_tolerance) if with_boundary else None
    per_image_miou = []
    loss_total, loss_count = 0.0, 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["mask"]
        with torch.autocast("cuda", enabled=(device == "cuda")):
            logits = model(images)
        if criterion is not None:
            loss_total += criterion(logits.float(), targets.to(device)).item()
            loss_count += 1
        predictions = logits.float().argmax(dim=1).cpu()
        confusion.update(predictions, targets)
        if with_boundary:
            # One score per test image; the bootstrap and the paired tests
            # in aggregate_results.py resample these.
            single = ConfusionMatrixMeter(num_classes)
            single.update(predictions, targets)
            per_image_miou.append(single.mean_iou())
        if boundary is not None:
            for i in range(predictions.shape[0]):
                boundary.update(predictions[i].numpy(), targets[i].numpy())

    results = {
        "miou": confusion.mean_iou(),
        "dice": confusion.mean_dice(),
        "pixel_accuracy": confusion.pixel_accuracy(),
        "per_class_iou": confusion.per_class_iou().tolist(),
        "per_class_dice": confusion.per_class_dice().tolist(),
        "confusion_normalized": confusion.normalized_matrix().tolist(),
    }
    if criterion is not None:
        results["loss"] = loss_total / max(loss_count, 1)
    results["frequency_weighted_iou"] = confusion.frequency_weighted_iou()
    results["per_class_precision"] = confusion.per_class_precision().tolist()
    results["per_class_recall"] = confusion.per_class_recall().tolist()
    if with_boundary:
        results["confusion_counts"] = confusion.matrix.tolist()
        results["per_image_miou"] = per_image_miou
    if boundary is not None:
        results["boundary_f1"] = boundary.mean()
        results["per_class_boundary_f1"] = boundary.per_class().tolist()
    return results


def parse_args():
    """Read the command line into a namespace."""
    parser = argparse.ArgumentParser(description="Supervised baseline on CMP Facade.")
    parser.add_argument("--data", required=True, help="prepared data folder")
    parser.add_argument("--splits", default=None,
                        help="splits folder (default: <data>/splits)")
    parser.add_argument("--out", required=True, help="folder for checkpoints and logs")

    parser.add_argument("--ratio", type=int, default=100, choices=[10, 20, 30, 100],
                        help="percentage of training images that keep their labels")
    parser.add_argument("--seed", type=int, default=0, help="experiment seed")

    parser.add_argument("--encoder", default="resnet50")
    parser.add_argument("--attention", default="none",
                        choices=["none", "se", "scse", "cbam", "ca"])
    parser.add_argument("--skip-attention", action="store_true",
                        help="also apply the attention block to the skip features")
    parser.add_argument("--strip-pooling", action="store_true",
                        help="replace the ASPP image-pooling branch by strip pooling")
    parser.add_argument("--boundary-weight", type=float, default=0.0,
                        help="weight of the auxiliary boundary loss; 0 disables the head")
    parser.add_argument("--no-pretrain", action="store_true",
                        help="start from random weights instead of ImageNet")
    parser.add_argument("--no-normalize", action="store_true",
                        help="skip the ImageNet input normalisation")

    parser.add_argument("--iters", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--head-lr-mult", type=float, default=10.0)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--class-weighting", default="inverse_sqrt",
                        choices=["inverse_sqrt", "median_frequency", "none"])

    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--boundary-tolerance", type=int, default=2)
    parser.add_argument("--ema-decay", type=float, default=0.0,
                        help="evaluate and keep an EMA copy of the weights; 0 disables")
    parser.add_argument("--margin-weight", type=float, default=0.0,
                        help="weight of the MbLS logit-margin penalty; 0 disables")
    parser.add_argument("--margin", type=float, default=10.0, help="MbLS margin")
    parser.add_argument("--photometric", action="store_true",
                        help="random-intensity photometric augmentation on labelled images")
    parser.add_argument("--resume", action="store_true",
                        help="continue from last.pt if it exists")
    return parser.parse_args()


def main():
    """Train one model end to end and write its results to disk."""
    args = parse_args()
    splits_dir = args.splits or os.path.join(args.data, "splits")
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed)

    # At 100 percent every training image keeps its label, so the whole
    # training split is used and the seed only affects initialisation.
    if args.ratio == 100:
        labeled_ids = read_id_list(os.path.join(splits_dir, "train.txt"))
    else:
        labeled_ids = read_id_list(
            os.path.join(splits_dir, f"seed{args.seed}", f"labeled_{args.ratio}.txt")
        )
    val_ids = read_id_list(os.path.join(splits_dir, "val.txt"))
    test_ids = read_id_list(os.path.join(splits_dir, "test.txt"))

    label_map = json.load(open(os.path.join(args.data, "label_map.json")))
    num_classes = label_map["num_classes"]
    class_names = [c["name"] for c in label_map["classes"]]

    normalize = not args.no_normalize
    train_set = FacadeDataset(args.data, labeled_ids, "train",
                              crop_size=args.crop_size, normalize=normalize,
                              photometric=args.photometric)
    val_set = FacadeDataset(args.data, val_ids, "eval", normalize=normalize)
    test_set = FacadeDataset(args.data, test_ids, "eval", normalize=normalize)

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True,
        worker_init_fn=seed_worker, generator=make_generator(args.seed),
    )
    # Batch size 1 for evaluation because the images have different sizes and
    # resizing them would change the metric.
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=args.workers)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=args.workers)

    use_boundary = args.boundary_weight > 0
    model = build_model(num_classes, args.encoder, args.attention,
                        pretrained=not args.no_pretrain,
                        strip_pooling=args.strip_pooling,
                        skip_attention=args.skip_attention,
                        boundary_head=use_boundary).to(device)

    class_weights = None
    if args.class_weighting != "none":
        class_weights = compute_class_weights(
            os.path.join(args.data, "label_map.json"), args.class_weighting
        ).to(device)
    criterion = CombinedLoss(num_classes, class_weights, args.dice_weight)

    optimizer = torch.optim.AdamW(
        param_groups(model, args.lr, args.head_lr_mult), weight_decay=args.weight_decay
    )
    scheduler = build_scheduler(optimizer, args.iters)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    start_iteration, best_miou = 0, -1.0
    last_path = os.path.join(args.out, "last.pt")
    best_path = os.path.join(args.out, "best.pt")
    if args.resume and os.path.exists(last_path):
        start_iteration, best_miou = load_checkpoint(
            last_path, model, optimizer, scheduler, scaler, device
        )
        print(f"resumed from iteration {start_iteration} (best mIoU {best_miou:.4f})")

    # The EMA copy is not stored in last.pt; after a resume it restarts from
    # the current weights, which only shortens its averaging window.
    ema_model = None
    if args.ema_decay > 0:
        ema_model = copy.deepcopy(model)
        for parameter in ema_model.parameters():
            parameter.requires_grad_(False)

    logger = CSVLogger(os.path.join(args.out, "log.csv"),
                       ["iteration", "loss", "train_acc", "lr", "val_miou", "val_loss", "val_acc", "seconds"])
    print(f"device={device} | labeled={len(labeled_ids)} | val={len(val_ids)} | "
          f"test={len(test_ids)} | params={count_parameters(model) / 1e6:.1f}M")

    batches = infinite_loader(train_loader)
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    started = time.time()

    for iteration in range(start_iteration, args.iters):
        model.train()
        batch = next(batches)
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=(device == "cuda")):
            if use_boundary:
                logits, edge_logits = model(images, return_boundary=True)
                loss = criterion(logits, targets)
                # The boundary map is derived from the augmented mask, so it
                # always matches the crop the network was given.
                edge_target, edge_valid = boundary_targets(targets)
                loss = loss + args.boundary_weight * boundary_loss(
                    edge_logits, edge_target, edge_valid
                )
            else:
                logits = model(images)
                loss = criterion(logits, targets)
            if args.margin_weight > 0:
                loss = loss + args.margin_weight * margin_penalty(logits, targets, args.margin)
        scaler.scale(loss).backward()
        # Unscale before clipping, otherwise the threshold would apply to the
        # scaled gradients and would not mean what it says.
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if ema_model is not None:
            update_ema(ema_model, model, args.ema_decay)
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(batch_pixel_accuracy(logits.detach().float(), targets), images.size(0))

        step = iteration + 1
        if step % args.log_every == 0:
            print(f"iter {step}/{args.iters} | loss {loss_meter.avg:.4f} | "
                  f"lr {scheduler.get_last_lr()[0]:.2e} | {time.time() - started:.0f}s")

        if step % args.eval_every == 0 or step == args.iters:
            eval_model = ema_model if ema_model is not None else model
            metrics = evaluate(eval_model, val_loader, num_classes, device,
                               criterion=criterion)
            logger.log({
                "iteration": step, "loss": round(loss_meter.avg, 5),
                "train_acc": round(acc_meter.avg, 5),
                "lr": scheduler.get_last_lr()[0],
                "val_miou": round(metrics["miou"], 5),
                "val_loss": round(metrics["loss"], 5),
                "val_acc": round(metrics["pixel_accuracy"], 5),
                "seconds": round(time.time() - started, 1),
            })
            print(f"  val mIoU {metrics['miou']:.4f} (best {best_miou:.4f})")
            if metrics["miou"] > best_miou:
                best_miou = metrics["miou"]
                save_checkpoint(best_path, eval_model, optimizer, scheduler, scaler, step, best_miou)
            save_checkpoint(last_path, model, optimizer, scheduler, scaler, step, best_miou)
            loss_meter = AverageMeter()
            acc_meter = AverageMeter()

    # Final test run uses the best validation checkpoint, and this is the only
    # time the test split is touched in this script.
    load_checkpoint(best_path, model, device=device)
    test_metrics = evaluate(model, test_loader, num_classes, device,
                            with_boundary=True,
                            boundary_tolerance=args.boundary_tolerance)

    results = {
        "config": vars(args),
        "class_names": class_names,
        "num_labeled": len(labeled_ids),
        "params_inference": count_parameters(model, inference_only=True),
        "params_training": count_parameters(model),
        "best_val_miou": best_miou,
        "test": test_metrics,
        "minutes": round((time.time() - started) / 60, 1),
    }
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\ntest mIoU {test_metrics['miou']:.4f} | Dice {test_metrics['dice']:.4f} | "
          f"boundary F1 {test_metrics['boundary_f1']:.4f}")
    order = np.argsort(np.nan_to_num(test_metrics["per_class_iou"], nan=1.0))
    print("weakest classes:",
          ", ".join(f"{class_names[i]} {test_metrics['per_class_iou'][i]:.3f}" for i in order[:4]))


if __name__ == "__main__":
    main()
