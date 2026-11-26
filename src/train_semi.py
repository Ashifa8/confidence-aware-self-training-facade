"""
train_semi.py

Semi-supervised training on CMP Facade: a small labeled set plus the rest of
the training images with no labels used.

Two modes are implemented.

* offline_st (self-training): pseudo-labels were produced beforehand by
  generate_pseudo_labels.py from a supervised model. A fresh student is
  trained on the labeled images and on the pseudo-labeled images, keeping only
  pixels whose confidence passes the threshold. This answers research
  questions 2 and 3.
* fixmatch: pseudo-labels are made on the fly. A teacher, the exponential
  moving average of the student, predicts on the weakly augmented view; the
  student must reproduce those labels on a strongly augmented, CutMix-mixed
  view (FixMatch, Sohn et al., NeurIPS 2020; UniMatch-style segmentation,
  Yang et al., CVPR 2023).

The threshold is either "fixed" (one value for all classes) or "classwise"
(one value per class, scaled by how confident the model is on that class; see
classwise_thresholds in generate_pseudo_labels.py). The class-wise rule is
this project's contribution.

Ground truth of the unlabeled images is never used for training. The only
thing read from their masks is where padding was added, which is geometry.
"""

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from datasets import FacadeDataset, cutmix_batch
from generate_pseudo_labels import classwise_thresholds
from losses import CombinedLoss, compute_class_weights, confidence_weighted_ce, margin_penalty
from models import build_model, count_parameters, param_groups
from train_supervised import (batch_pixel_accuracy, build_scheduler, evaluate,
                              infinite_loader, update_ema)
from utils import (AverageMeter, CSVLogger, load_checkpoint, make_generator,
                   read_id_list, save_checkpoint, seed_worker, set_seed)

IGNORE_INDEX = 255
CONFIDENCE_BINS = 20


class PseudoLabelDataset(FacadeDataset):
    """
    Unlabeled images paired with stored pseudo-labels, in the strong pipeline.

    The pseudo-label mask is built when an item is loaded: a pixel keeps its
    predicted class if its confidence reaches the threshold of that class and
    is set to 255 (ignored) otherwise. Because the threshold is applied here,
    the same stored files serve every threshold setting.
    """

    def __init__(self, root, ids, pseudo_dir, thresholds, encode_confidence=False, **kwargs):
        """
        Args:
            root (str): prepared data folder.
            ids (list[str]): unlabeled image IDs.
            pseudo_dir (str): folder written by generate_pseudo_labels.py.
            thresholds (list[float]): one threshold per class.
            encode_confidence (bool): also carry each pixel's confidence
                through the augmentation (see encode_pseudo / decode_pseudo),
                which the soft-weighted loss needs.
            **kwargs: passed on to FacadeDataset (crop size, scales).
        """
        super().__init__(root, ids, mode="train_strong", **kwargs)
        self.pseudo_dir = pseudo_dir
        self.thresholds = np.asarray(thresholds, dtype=np.float32)
        self.encode_confidence = encode_confidence

    def _load(self, index):
        """
        Open an image and build its thresholded pseudo-label mask.

        Args:
            index (int): position in the ID list.

        Returns:
            tuple[PIL.Image, PIL.Image]: the RGB image and the pseudo mask.
        """
        stem = os.path.join(self.root, self.ids[index])
        image = Image.open(stem + ".jpg").convert("RGB")
        stored = np.load(os.path.join(self.pseudo_dir, self.ids[index] + ".npz"))
        prediction = stored["prediction"]
        confidence = stored["confidence"].astype(np.float32) / 255.0
        keep = confidence >= self.thresholds[prediction]
        if self.encode_confidence:
            value = encode_pseudo(prediction, confidence, len(self.thresholds))
            mask = np.where(keep, value, IGNORE_INDEX).astype(np.uint8)
        else:
            mask = np.where(keep, prediction, IGNORE_INDEX).astype(np.uint8)
        return image, Image.fromarray(mask)


def encode_pseudo(prediction, confidence, num_classes):
    """
    Pack a class and a coarse confidence into one uint8 value per pixel.

    The augmentation code resizes, crops and flips an image together with one
    single-channel mask using nearest-neighbour sampling, so any value stored
    in the mask survives unchanged. Storing bin * C + class (20 confidence
    bins, 12 classes: at most 239) lets the confidence follow the same
    geometry as the label with no change to the augmentation code; 255 still
    means ignore.

    Args:
        prediction (np.ndarray): class IDs.
        confidence (np.ndarray): confidence in 0..1.
        num_classes (int): number of classes.

    Returns:
        np.ndarray: packed values as int64.
    """
    bins = np.minimum((confidence * CONFIDENCE_BINS).astype(np.int64), CONFIDENCE_BINS - 1)
    return bins * num_classes + prediction.astype(np.int64)


def decode_pseudo(packed, num_classes):
    """
    Undo encode_pseudo on a batch of masks.

    Args:
        packed (torch.Tensor): packed masks, (N, H, W), 255 for ignored.
        num_classes (int): number of classes.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: class IDs with 255 for ignored, and
        the confidence at the centre of each pixel's bin (0 where ignored).
    """
    valid = packed != IGNORE_INDEX
    safe = torch.where(valid, packed, torch.zeros_like(packed))
    classes = torch.where(valid, safe % num_classes, torch.full_like(packed, IGNORE_INDEX))
    confidence = ((safe // num_classes).float() + 0.5) / CONFIDENCE_BINS
    return classes, confidence * valid.float()


def masked_loss(criterion, logits, target):
    """
    Apply the segmentation loss only if some pixel of the target is valid.

    Cross-entropy over zero valid pixels is not a number, so a batch where
    every pseudo-label was thresholded away has to contribute nothing instead.

    Args:
        criterion (CombinedLoss): the loss.
        logits (torch.Tensor): student output, (N, C, H, W).
        target (torch.Tensor): class IDs with 255 for ignored, (N, H, W).

    Returns:
        torch.Tensor: the scalar loss, zero when nothing is valid.
    """
    if (target != IGNORE_INDEX).sum() == 0:
        return logits.sum() * 0.0
    return criterion(logits, target)


@torch.no_grad()
def update_teacher(teacher, student, decay):
    """
    Move the teacher towards the student (exponential moving average).

    Parameters are averaged; buffers such as batch-norm statistics are
    copied, because averaging running counters has no meaning.

    Args:
        teacher (torch.nn.Module): the EMA model, updated in place.
        student (torch.nn.Module): the trained model.
        decay (float): weight kept from the teacher, e.g. 0.99.
    """
    for t, s in zip(teacher.parameters(), student.parameters()):
        t.mul_(decay).add_(s.detach(), alpha=1.0 - decay)
    for t, s in zip(teacher.buffers(), student.buffers()):
        t.copy_(s)


def parse_args():
    """Read the command line into a namespace."""
    parser = argparse.ArgumentParser(description="Semi-supervised training on CMP Facade.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ratio", type=int, required=True, choices=[10, 20, 30])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", default="offline_st", choices=["offline_st", "fixmatch"])
    parser.add_argument("--threshold", default="fixed", choices=["fixed", "classwise"])
    parser.add_argument("--tau", type=float, default=0.8, help="global threshold")
    parser.add_argument("--pseudo-dir", default=None, help="needed for offline_st")
    parser.add_argument("--init", default=None,
                        help="supervised checkpoint to start from (fixmatch)")
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--unlabeled-weight", type=float, default=1.0)
    parser.add_argument("--no-cutmix", action="store_true")
    parser.add_argument("--soft-weight", action="store_true",
                        help="offline: weight each pseudo-labelled pixel by its confidence "
                             "(CW-BASS, IJCNN 2025) instead of a hard keep/drop decision")
    parser.add_argument("--eval-ema", type=float, default=0.0,
                        help="offline: evaluate and keep an EMA copy of the student; 0 disables")
    parser.add_argument("--margin-weight", type=float, default=0.0,
                        help="weight of the MbLS logit-margin penalty on labelled pixels")
    parser.add_argument("--margin", type=float, default=10.0)
    parser.add_argument("--photometric", action="store_true",
                        help="random-intensity photometric augmentation on labelled images")
    parser.add_argument("--no-pretrain", action="store_true",
                        help="random initialisation instead of ImageNet (smoke tests)")

    parser.add_argument("--encoder", default="resnet50")
    parser.add_argument("--attention", default="none",
                        choices=["none", "se", "scse", "cbam", "ca"])
    parser.add_argument("--skip-attention", action="store_true")
    parser.add_argument("--strip-pooling", action="store_true")

    parser.add_argument("--iters", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--head-lr-mult", type=float, default=10.0)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--boundary-tolerance", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    """Train one semi-supervised model and write its results to disk."""
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)

    label_map_path = os.path.join(args.data, "label_map.json")
    label_map = json.load(open(label_map_path))
    num_classes = label_map["num_classes"]
    class_names = [c["name"] for c in label_map["classes"]]

    seed_dir = os.path.join(args.splits, f"seed{args.seed}")
    labeled_ids = read_id_list(os.path.join(seed_dir, f"labeled_{args.ratio}.txt"))
    unlabeled_ids = read_id_list(os.path.join(seed_dir, f"unlabeled_{args.ratio}.txt"))
    val_ids = read_id_list(os.path.join(args.splits, "val.txt"))
    test_ids = read_id_list(os.path.join(args.splits, "test.txt"))

    # Thresholds. Offline: read the quality file made together with the
    # pseudo-labels. Online: start from the global value and adapt per class.
    class_thresholds = [args.tau] * num_classes
    if args.mode == "offline_st":
        if not args.pseudo_dir:
            raise SystemExit("--pseudo-dir is required for offline_st")
        stats = json.load(open(os.path.join(args.pseudo_dir, "pseudo_stats.json")))
        if args.threshold == "classwise":
            class_thresholds = classwise_thresholds(stats["mean_confidence"], args.tau)

    labeled_set = FacadeDataset(args.data, labeled_ids, "train", crop_size=args.crop_size,
                                photometric=args.photometric)
    if args.mode == "offline_st":
        unlabeled_set = PseudoLabelDataset(args.data, unlabeled_ids, args.pseudo_dir,
                                           class_thresholds,
                                           encode_confidence=args.soft_weight,
                                           crop_size=args.crop_size)
    else:
        unlabeled_set = FacadeDataset(args.data, unlabeled_ids, "train_strong",
                                      crop_size=args.crop_size)
    val_set = FacadeDataset(args.data, val_ids, "eval")
    test_set = FacadeDataset(args.data, test_ids, "eval")

    def make_loader(dataset, offset):
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, pin_memory=True, drop_last=True,
                          worker_init_fn=seed_worker,
                          generator=make_generator(args.seed + offset))

    labeled_batches = infinite_loader(make_loader(labeled_set, 0))
    unlabeled_batches = infinite_loader(make_loader(unlabeled_set, 1000))
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=args.workers)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=args.workers)

    model = build_model(num_classes, args.encoder, args.attention,
                        pretrained=(args.init is None and not args.no_pretrain),
                        strip_pooling=args.strip_pooling,
                        skip_attention=args.skip_attention).to(device)
    if args.init:
        load_checkpoint(args.init, model, device=device)

    teacher = None
    if args.mode == "fixmatch":
        teacher = copy.deepcopy(model).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    # Offline students can keep an EMA copy purely for evaluation; online
    # training already has one, the teacher.
    ema_model = None
    if teacher is None and args.eval_ema > 0:
        ema_model = copy.deepcopy(model)
        for p in ema_model.parameters():
            p.requires_grad_(False)

    class_weights = compute_class_weights(label_map_path).to(device)
    criterion = CombinedLoss(num_classes, class_weights, args.dice_weight)
    optimizer = torch.optim.AdamW(param_groups(model, args.lr, args.head_lr_mult),
                                  weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, args.iters)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    start_iteration, best_miou = 0, -1.0
    last_path = os.path.join(args.out, "last.pt")
    best_path = os.path.join(args.out, "best.pt")
    if args.resume and os.path.exists(last_path):
        start_iteration, best_miou = load_checkpoint(last_path, model, optimizer,
                                                     scheduler, scaler, device)
        if teacher is not None:
            teacher.load_state_dict(model.state_dict())
        if ema_model is not None:
            ema_model.load_state_dict(model.state_dict())

    logger = CSVLogger(os.path.join(args.out, "log.csv"),
                       ["iteration", "loss", "train_acc", "coverage", "lr", "val_miou",
                        "val_loss", "val_acc", "seconds"])
    print(f"device={device} | mode={args.mode} | threshold={args.threshold} tau={args.tau} | "
          f"labeled={len(labeled_ids)} unlabeled={len(unlabeled_ids)}")

    # Running mean confidence per predicted class, used by the online
    # class-wise threshold.
    running_confidence = torch.full((num_classes,), 0.5, device=device)

    loss_meter, coverage_meter = AverageMeter(), AverageMeter()
    acc_meter = AverageMeter()
    started = time.time()

    for iteration in range(start_iteration, args.iters):
        model.train()
        labeled = next(labeled_batches)
        unlabeled = next(unlabeled_batches)
        images = labeled["image"].to(device, non_blocking=True)
        targets = labeled["mask"].to(device, non_blocking=True)
        strong = unlabeled["image_strong"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=(device == "cuda")):
            labeled_logits = model(images)
            supervised = criterion(labeled_logits, targets)
            if args.margin_weight > 0:
                supervised = supervised + args.margin_weight * margin_penalty(
                    labeled_logits, targets, args.margin)

            pseudo_confidence = None
            if args.mode == "offline_st":
                pseudo = unlabeled["mask"].to(device, non_blocking=True)
                if args.soft_weight:
                    pseudo, pseudo_confidence = decode_pseudo(pseudo, num_classes)
            else:
                weak = unlabeled["image_weak"].to(device, non_blocking=True)
                padding = unlabeled["mask"].to(device) == IGNORE_INDEX
                with torch.no_grad():
                    probabilities = teacher(weak).float().softmax(dim=1)
                    confidence, prediction = probabilities.max(dim=1)
                    if args.threshold == "classwise":
                        # Per-class running mean of the teacher's confidence.
                        for c in range(num_classes):
                            selected = confidence[prediction == c]
                            if selected.numel() > 0:
                                running_confidence[c] = 0.99 * running_confidence[c] \
                                    + 0.01 * selected.mean()
                        taus = torch.tensor(classwise_thresholds(
                            running_confidence.tolist(), args.tau), device=device)
                        per_pixel_tau = taus[prediction]
                    else:
                        per_pixel_tau = args.tau
                    keep = (confidence >= per_pixel_tau) & ~padding
                    pseudo = torch.where(keep, prediction,
                                         torch.full_like(prediction, IGNORE_INDEX))
                if not args.no_cutmix:
                    strong, pseudo = cutmix_batch(strong, pseudo)

            strong_logits = model(strong)
            if pseudo_confidence is not None and (pseudo != IGNORE_INDEX).any():
                # Every kept pixel counts in proportion to the teacher's
                # confidence; the threshold here only removes near-random ones.
                weighted, _ = confidence_weighted_ce(strong_logits, pseudo, pseudo_confidence,
                                                     args.tau, class_weights)
                unsupervised = weighted + args.dice_weight * criterion.dice(strong_logits, pseudo)
            else:
                unsupervised = masked_loss(criterion, strong_logits, pseudo)
            loss = supervised + args.unlabeled_weight * unsupervised

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if teacher is not None:
            update_teacher(teacher, model, args.ema_decay)
        if ema_model is not None:
            update_ema(ema_model, model, args.eval_ema)

        valid_pixels = (pseudo != IGNORE_INDEX).float().mean().item()
        loss_meter.update(loss.item(), images.size(0))
        coverage_meter.update(valid_pixels, images.size(0))
        acc_meter.update(batch_pixel_accuracy(labeled_logits.detach().float(), targets),
                         images.size(0))

        step = iteration + 1
        if step % args.log_every == 0:
            print(f"iter {step}/{args.iters} | loss {loss_meter.avg:.4f} | "
                  f"coverage {coverage_meter.avg:.3f} | {time.time() - started:.0f}s")

        if step % args.eval_every == 0 or step == args.iters:
            eval_model = teacher if teacher is not None else (ema_model if ema_model is not None else model)
            metrics = evaluate(eval_model, val_loader, num_classes, device,
                               criterion=criterion)
            logger.log({"iteration": step, "loss": round(loss_meter.avg, 5),
                        "train_acc": round(acc_meter.avg, 5),
                        "coverage": round(coverage_meter.avg, 4),
                        "lr": scheduler.get_last_lr()[0],
                        "val_miou": round(metrics["miou"], 5),
                        "val_loss": round(metrics["loss"], 5),
                        "val_acc": round(metrics["pixel_accuracy"], 5),
                        "seconds": round(time.time() - started, 1)})
            print(f"  val mIoU {metrics['miou']:.4f} (best {best_miou:.4f})")
            if metrics["miou"] > best_miou:
                best_miou = metrics["miou"]
                save_checkpoint(best_path, eval_model, optimizer, scheduler, scaler,
                                step, best_miou)
            save_checkpoint(last_path, model, optimizer, scheduler, scaler, step, best_miou)
            loss_meter, coverage_meter = AverageMeter(), AverageMeter()
            acc_meter = AverageMeter()

    final_model = teacher if teacher is not None else model
    load_checkpoint(best_path, final_model, device=device)
    test_metrics = evaluate(final_model, test_loader, num_classes, device,
                            with_boundary=True,
                            boundary_tolerance=args.boundary_tolerance)

    results = {
        "config": vars(args), "class_names": class_names,
        "num_labeled": len(labeled_ids), "num_unlabeled": len(unlabeled_ids),
        "class_thresholds": class_thresholds,
        "params_inference": count_parameters(final_model, inference_only=True),
        "best_val_miou": best_miou, "test": test_metrics,
        "minutes": round((time.time() - started) / 60, 1),
    }
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\ntest mIoU {test_metrics['miou']:.4f} | Dice {test_metrics['dice']:.4f} | "
          f"boundary F1 {test_metrics['boundary_f1']:.4f}")


if __name__ == "__main__":
    main()
