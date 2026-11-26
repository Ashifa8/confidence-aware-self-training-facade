"""
generate_pseudo_labels.py

Run a trained supervised model over the unlabeled training images, save its
predictions as pseudo-labels, and measure how good they are.

Two things come out of one pass:

* One .npz file per image holding the predicted class and the confidence,
  both as uint8. The confidence is kept so that any threshold can be applied
  later without running the model again, which is what makes the threshold
  study (research question 3) cheap.
* pseudo_stats.json, which records for every confidence level how many pixels
  would be kept and how many of those are correct. The ground-truth masks of
  the unlabeled images are read here and ONLY here, to evaluate the quality of
  the pseudo-labels. Training never sees them.

Predictions use horizontal-flip test-time augmentation: the softmax of the
image and of its mirror image are averaged. This makes the confidence
estimate steadier at almost no cost.
"""

import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import FacadeDataset
from models import build_model
from utils import load_checkpoint, read_id_list

IGNORE_INDEX = 255
NUM_BINS = 100


@torch.no_grad()
def predict_with_flip(model, image, temperature=1.0):
    """
    Average the softmax of an image and of its horizontal mirror.

    Args:
        model (torch.nn.Module): the network in eval mode.
        image (torch.Tensor): batch of shape (1, 3, H, W).
        temperature (float): divides the logits before the softmax. 1.0
            leaves the network's own confidence unchanged; a value above 1
            makes it less extreme (see fit_temperature).

    Returns:
        torch.Tensor: probabilities of shape (1, C, H, W).
    """
    with torch.autocast("cuda", enabled=image.is_cuda):
        straight = (model(image).float() / temperature).softmax(dim=1)
        mirrored = (model(torch.flip(image, dims=[3])).float() / temperature).softmax(dim=1)
    return 0.5 * (straight + torch.flip(mirrored, dims=[3]))


@torch.no_grad()
def collect_validation_logits(model, loader, device, pixels_per_image=20000, seed=0):
    """
    Gather logits and labels of a random sample of validation pixels.

    Storing every pixel of every image would need gigabytes, and a single
    temperature is fitted well by a sample of this size.

    Args:
        model (torch.nn.Module): the network in eval mode.
        loader (DataLoader): validation loader with batch size 1.
        device (str): "cuda" or "cpu".
        pixels_per_image (int): sample size per image.
        seed (int): seed of the pixel sampling.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: logits (N, C) and labels (N,).
    """
    generator = torch.Generator().manual_seed(seed)
    all_logits, all_labels = [], []
    for batch in loader:
        with torch.autocast("cuda", enabled=(device == "cuda")):
            logits = model(batch["image"].to(device)).float()[0].cpu()
        labels = batch["mask"][0]
        logits = logits.permute(1, 2, 0).reshape(-1, logits.shape[0])
        labels = labels.reshape(-1)
        valid = (labels != IGNORE_INDEX).nonzero().squeeze(1)
        if valid.numel() > pixels_per_image:
            valid = valid[torch.randperm(valid.numel(), generator=generator)[:pixels_per_image]]
        all_logits.append(logits[valid])
        all_labels.append(labels[valid])
    return torch.cat(all_logits), torch.cat(all_labels)


def fit_temperature(logits, labels):
    """
    Find the single temperature that minimises the validation cross-entropy.

    This is temperature scaling (Guo et al., "On Calibration of Modern Neural
    Networks", ICML 2017). It does not change which class a pixel is given,
    only how sure the network claims to be, so after it a confidence of 0.8
    really does mean roughly 80 percent of such pixels are right. The
    temperature is fitted on the validation split, whose labels are part of
    the labelled budget of the project, and never on the test split.

    Args:
        logits (torch.Tensor): validation logits, (N, C).
        labels (torch.Tensor): validation labels, (N,).

    Returns:
        float: the temperature, limited to the range 0.5 to 10 so that a
        degenerate validation fit cannot produce an absurd value.
    """
    log_t = torch.zeros(1, requires_grad=True)
    optimiser = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        optimiser.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimiser.step(closure)
    return min(max(float(log_t.exp().item()), 0.5), 10.0)


RELIABILITY_SCORES = ("max_prob", "margin", "neg_entropy")


def reliability_scores(probabilities):
    """
    Three per-pixel scores of how much a prediction can be trusted.

    * max_prob: the largest class probability (what a threshold uses);
    * margin: largest minus second-largest probability;
    * neg_entropy: one minus the entropy of the distribution divided by its
      maximum, log(C).

    All three lie in 0..1, higher meaning more trustworthy. Comparing how well
    each separates correct from wrong pixels (AUROC) is the diagnosis the
    ICCV 2025 study of pseudo-label selection (Liu and Liu) recommends.

    Args:
        probabilities (torch.Tensor): (1, C, H, W).

    Returns:
        dict[str, np.ndarray]: one (H, W) array per score.
    """
    top2 = probabilities.topk(2, dim=1).values[0]
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=1)[0]
    entropy = entropy / np.log(probabilities.shape[1])
    return {"max_prob": top2[0].cpu().numpy(),
            "margin": (top2[0] - top2[1]).cpu().numpy(),
            "neg_entropy": (1.0 - entropy).clamp(0, 1).cpu().numpy()}


def auroc_from_histograms(correct_hist, wrong_hist):
    """
    Area under the ROC curve for separating correct from wrong pixels.

    It is the probability that a random correct pixel scores higher than a
    random wrong one (ties count half). 0.5 means the score is useless for
    selection, 1.0 means a perfect threshold exists.

    Args:
        correct_hist (np.ndarray): counts of correct pixels per score bin.
        wrong_hist (np.ndarray): counts of wrong pixels per score bin.

    Returns:
        float: the AUROC, or NaN if one of the groups is empty.
    """
    n_correct, n_wrong = correct_hist.sum(), wrong_hist.sum()
    if n_correct == 0 or n_wrong == 0:
        return float("nan")
    wrong_below = np.cumsum(wrong_hist) - wrong_hist
    pairs = (correct_hist * (wrong_below + 0.5 * wrong_hist)).sum()
    return float(pairs / (n_correct * n_wrong))


def classwise_thresholds(mean_confidence, global_threshold, floor=0.5):
    """
    Turn a global threshold into one threshold per class.

    A model is usually less confident about rare classes, so one fixed
    threshold throws away most of their pixels. Here the threshold of a class
    is the global one scaled by how confident the model is on that class
    relative to its most confident class, which is the idea used by FreeMatch
    (Wang et al., ICLR 2023) and by the class-adaptive methods built on it.
    A floor stops the threshold of a very uncertain class from dropping to a
    level where almost everything passes.

    Args:
        mean_confidence (list[float]): mean confidence of the pixels
            predicted as each class.
        global_threshold (float): the fixed threshold being adapted.
        floor (float): smallest allowed per-class threshold.

    Returns:
        list[float]: one threshold per class.
    """
    mean_confidence = np.asarray(mean_confidence, dtype=np.float64)
    top = max(mean_confidence.max(), 1e-8)
    return np.maximum(global_threshold * mean_confidence / top, floor).tolist()


def quality_at_thresholds(hist_total, hist_correct, thresholds):
    """
    Coverage and accuracy of the pseudo-labels for given per-class thresholds.

    The histograms hold, for every predicted class and every 0.01-wide
    confidence bin, how many pixels fall there and how many are correct. A
    threshold is therefore applied by summing the bins at or above it.

    Args:
        hist_total (np.ndarray): pixel counts, shape (C, NUM_BINS).
        hist_correct (np.ndarray): correct pixel counts, same shape.
        thresholds (list[float]): one threshold per class.

    Returns:
        dict: overall coverage and accuracy plus the same per class.
    """
    num_classes = hist_total.shape[0]
    kept = np.zeros(num_classes)
    correct = np.zeros(num_classes)
    for c in range(num_classes):
        start = min(NUM_BINS - 1, int(np.ceil(thresholds[c] * NUM_BINS)))
        kept[c] = hist_total[c, start:].sum()
        correct[c] = hist_correct[c, start:].sum()
    total = hist_total.sum()
    return {
        "coverage": float(kept.sum() / max(total, 1)),
        "accuracy": float(correct.sum() / max(kept.sum(), 1)),
        "per_class_coverage": (kept / np.maximum(hist_total.sum(axis=1), 1)).tolist(),
        "per_class_accuracy": (correct / np.maximum(kept, 1)).tolist(),
    }


def expected_calibration_error(hist_total, hist_correct, bins=10):
    """
    Expected calibration error and the reliability diagram data.

    Args:
        hist_total (np.ndarray): pixel counts, shape (C, NUM_BINS).
        hist_correct (np.ndarray): correct counts, same shape.
        bins (int): number of confidence bins for the diagram.

    Returns:
        tuple[float, list[dict]]: the ECE and one dict per bin with its mean
        confidence, accuracy and pixel share.
    """
    total = hist_total.sum(axis=0)
    correct = hist_correct.sum(axis=0)
    grand_total = max(total.sum(), 1)
    per_bin = NUM_BINS // bins
    ece, diagram = 0.0, []
    for b in range(bins):
        lo, hi = b * per_bin, (b + 1) * per_bin
        count = total[lo:hi].sum()
        if count == 0:
            continue
        accuracy = correct[lo:hi].sum() / count
        centres = (np.arange(lo, hi) + 0.5) / NUM_BINS
        confidence = float((centres * total[lo:hi]).sum() / count)
        ece += count / grand_total * abs(accuracy - confidence)
        diagram.append({"confidence": confidence, "accuracy": float(accuracy),
                        "share": float(count / grand_total)})
    return float(ece), diagram


def parse_args():
    """Read the command line into a namespace."""
    parser = argparse.ArgumentParser(description="Generate and evaluate pseudo-labels.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--checkpoint", required=True, help="best.pt of the teacher run")
    parser.add_argument("--out", required=True, help="folder for the pseudo-labels")
    parser.add_argument("--ratio", type=int, required=True, choices=[10, 20, 30])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--encoder", default="resnet50")
    parser.add_argument("--attention", default="none",
                        choices=["none", "se", "scse", "cbam", "ca"])
    parser.add_argument("--skip-attention", action="store_true")
    parser.add_argument("--strip-pooling", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--calibrate", action="store_true",
                        help="rescale the confidence with a temperature fitted on the validation split")
    return parser.parse_args()


def main():
    """Predict on the unlabeled split, save pseudo-labels and quality statistics."""
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    label_map = json.load(open(os.path.join(args.data, "label_map.json")))
    num_classes = label_map["num_classes"]

    ids = read_id_list(os.path.join(args.splits, f"seed{args.seed}",
                                    f"unlabeled_{args.ratio}.txt"))
    model = build_model(num_classes, args.encoder, args.attention, pretrained=False,
                        strip_pooling=args.strip_pooling,
                        skip_attention=args.skip_attention).to(device)
    load_checkpoint(args.checkpoint, model, device=device)
    model.eval()

    loader = DataLoader(FacadeDataset(args.data, ids, "eval"), batch_size=1,
                        shuffle=False, num_workers=args.workers)

    temperature = 1.0
    if args.calibrate:
        val_ids = read_id_list(os.path.join(args.splits, "val.txt"))
        val_loader = DataLoader(FacadeDataset(args.data, val_ids, "eval"), batch_size=1,
                                shuffle=False, num_workers=args.workers)
        val_logits, val_labels = collect_validation_logits(model, val_loader, device)
        temperature = fit_temperature(val_logits, val_labels)
        print(f"fitted temperature {temperature:.3f}")
    os.makedirs(args.out, exist_ok=True)

    hist_total = np.zeros((num_classes, NUM_BINS))
    hist_correct = np.zeros((num_classes, NUM_BINS))
    confidence_sum = np.zeros(num_classes)
    confidence_count = np.zeros(num_classes)

    score_hist = {k: np.zeros((2, NUM_BINS)) for k in RELIABILITY_SCORES}
    for batch in loader:
        image = batch["image"].to(device)
        probabilities = predict_with_flip(model, image, temperature)
        scores = reliability_scores(probabilities)
        confidence, prediction = probabilities.max(dim=1)
        confidence = confidence[0].cpu().numpy()
        prediction = prediction[0].cpu().numpy().astype(np.uint8)
        truth = batch["mask"][0].numpy()

        image_id = batch["id"][0]
        path = os.path.join(args.out, image_id + ".npz")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, prediction=prediction,
                            confidence=np.round(confidence * 255).astype(np.uint8))

        valid = truth != IGNORE_INDEX
        bins = np.minimum((confidence * NUM_BINS).astype(int), NUM_BINS - 1)[valid]
        pred_valid = prediction[valid].astype(int)
        right = (prediction[valid] == truth[valid])
        for key, score in scores.items():
            score_bins = np.minimum((score[valid] * NUM_BINS).astype(int), NUM_BINS - 1)
            score_hist[key][0] += np.bincount(score_bins[right], minlength=NUM_BINS)
            score_hist[key][1] += np.bincount(score_bins[~right], minlength=NUM_BINS)
        flat = pred_valid * NUM_BINS + bins
        hist_total += np.bincount(flat, minlength=num_classes * NUM_BINS).reshape(num_classes, NUM_BINS)
        hist_correct += np.bincount(flat[right], minlength=num_classes * NUM_BINS).reshape(num_classes, NUM_BINS)
        confidence_sum += np.bincount(pred_valid, weights=confidence[valid], minlength=num_classes)
        confidence_count += np.bincount(pred_valid, minlength=num_classes)

    mean_confidence = (confidence_sum / np.maximum(confidence_count, 1)).tolist()
    ece, diagram = expected_calibration_error(hist_total, hist_correct)

    fixed, classwise = {}, {}
    for tau in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        fixed[str(tau)] = quality_at_thresholds(hist_total, hist_correct, [tau] * num_classes)
    class_taus = {}
    for tau in (0.7, 0.8, 0.9):
        taus = classwise_thresholds(mean_confidence, tau)
        class_taus[str(tau)] = taus
        classwise[str(tau)] = quality_at_thresholds(hist_total, hist_correct, taus)

    stats = {
        "ratio": args.ratio, "seed": args.seed, "num_images": len(ids),
        "class_names": [c["name"] for c in label_map["classes"]],
        "mean_confidence": mean_confidence, "ece": ece, "reliability": diagram,
        "fixed": fixed, "classwise": classwise, "classwise_thresholds": class_taus,
        "pixels_per_class": hist_total.sum(axis=1).tolist(),
        "temperature": temperature, "calibrated": bool(args.calibrate),
        "auroc": {k: auroc_from_histograms(h[0], h[1]) for k, h in score_hist.items()},
    }
    with open(os.path.join(args.out, "pseudo_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print(f"{len(ids)} images | ECE {ece:.4f} | AUROC " + ", ".join(
        f"{k} {v:.3f}" for k, v in stats["auroc"].items()))
    for tau in ("0.7", "0.8", "0.9"):
        print(f"tau {tau}: coverage {fixed[tau]['coverage']:.3f} acc {fixed[tau]['accuracy']:.3f}"
              f" | classwise coverage {classwise[tau]['coverage']:.3f} acc {classwise[tau]['accuracy']:.3f}")


if __name__ == "__main__":
    main()
