"""
losses.py

Loss functions for CMP Facade segmentation.

The dataset is strongly imbalanced: facade covers about 40 percent of all
pixels while door covers about 1.2 percent. A plain cross-entropy therefore
reaches a low loss by predicting the large classes well and ignoring the
small ones, which is exactly the behaviour the class-wise analysis in this
project is meant to measure. Two standard corrections are provided:

* class weights inside cross-entropy, so a door pixel counts for more than a
  facade pixel;
* a soft Dice term, which is computed per class and so treats a small class
  as being as important as a large one.

The combination of weighted cross-entropy and Dice is what Duran et al.
(arXiv 2511.18882, 2025) used on this dataset, which makes it a sensible
default for a comparable baseline.

Every loss here understands the ignore value 255 and leaves those pixels out,
which matters because padded regions are filled with it.
"""

import json

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = 255


def compute_class_weights(label_map_path, mode="inverse_sqrt", clip=10.0):
    """
    Turn the class pixel counts into weights for cross-entropy.

    Two schemes are available:

    * "inverse_sqrt": weight is 1/sqrt(frequency), normalised to mean 1. This
      is a middle ground; plain 1/frequency gives a weight of about 32 to the
      door class and makes training unstable.
    * "median_frequency": weight is median(frequencies)/frequency, the scheme
      used by SegNet and common in the segmentation literature.

    Args:
        label_map_path (str): path to label_map.json written by convert_masks.py.
        mode (str): "inverse_sqrt" or "median_frequency".
        clip (float): largest allowed weight, to stop a rare class from
            dominating the gradient.

    Returns:
        torch.Tensor: weights of shape (num_classes,), float32.
    """
    with open(label_map_path) as f:
        label_map = json.load(f)
    frequencies = torch.tensor(
        [c["frequency"] for c in label_map["classes"]], dtype=torch.float32
    )
    frequencies = frequencies.clamp_min(1e-8)

    if mode == "inverse_sqrt":
        weights = 1.0 / frequencies.sqrt()
    elif mode == "median_frequency":
        weights = frequencies.median() / frequencies
    else:
        raise ValueError(f"Unknown weighting mode: {mode}")

    weights = weights / weights.mean()
    return weights.clamp(max=clip)


class DiceLoss(nn.Module):
    """
    Soft Dice loss averaged over classes, ignoring pixels labelled 255.

    Dice measures overlap per class, so a class with few pixels contributes
    as much as a large one. It is used together with cross-entropy rather
    than on its own, because Dice alone gives noisy gradients early in
    training when predictions are close to uniform.
    """

    def __init__(self, num_classes, smooth=1.0, ignore_index=IGNORE_INDEX):
        """
        Args:
            num_classes (int): number of classes, 12 here.
            smooth (float): constant added to numerator and denominator to
                avoid dividing by zero for a class absent from the batch.
            ignore_index (int): label value to leave out.
        """
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits, target):
        """
        Args:
            logits (torch.Tensor): raw model output, shape (N, C, H, W).
            target (torch.Tensor): class IDs, shape (N, H, W).

        Returns:
            torch.Tensor: scalar loss, 1 minus the mean Dice score.
        """
        probabilities = logits.softmax(dim=1)
        valid = (target != self.ignore_index)

        # Replace ignored pixels by class 0 so one-hot encoding works, then
        # mask them out so they contribute nothing.
        safe_target = torch.where(valid, target, torch.zeros_like(target))
        one_hot = F.one_hot(safe_target, self.num_classes).permute(0, 3, 1, 2).float()

        mask = valid.unsqueeze(1).float()
        probabilities = probabilities * mask
        one_hot = one_hot * mask

        dims = (0, 2, 3)
        intersection = (probabilities * one_hot).sum(dims)
        cardinality = probabilities.sum(dims) + one_hot.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """
    Weighted cross-entropy plus a scaled soft Dice term.

    This is the default supervised loss of the project. The Dice weight of
    0.5 follows the setting Duran et al. used on CMP.
    """

    def __init__(self, num_classes, class_weights=None, dice_weight=0.5,
                 ignore_index=IGNORE_INDEX):
        """
        Args:
            num_classes (int): number of classes.
            class_weights (torch.Tensor or None): per-class weights for the
                cross-entropy term; None means all classes count equally.
            dice_weight (float): how much the Dice term contributes. Set to 0
                to train with cross-entropy alone, which is one of the
                ablation rows.
            ignore_index (int): label value to leave out.
        """
        super().__init__()
        self.cross_entropy = nn.CrossEntropyLoss(
            weight=class_weights, ignore_index=ignore_index
        )
        self.dice = DiceLoss(num_classes, ignore_index=ignore_index)
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        """
        Args:
            logits (torch.Tensor): raw model output, shape (N, C, H, W).
            target (torch.Tensor): class IDs, shape (N, H, W).

        Returns:
            torch.Tensor: the scalar combined loss.
        """
        loss = self.cross_entropy(logits, target)
        if self.dice_weight > 0:
            loss = loss + self.dice_weight * self.dice(logits, target)
        return loss


def confidence_weighted_ce(logits, pseudo_target, confidence, threshold,
                           class_weights=None, ignore_index=IGNORE_INDEX):
    """
    Cross-entropy on pseudo-labels, weighted by how confident each pixel is.

    Pixels below `threshold` are dropped entirely. The pixels that remain are
    weighted by their confidence, so a pixel the teacher is barely sure about
    counts for less than a clear one. Weighting rather than plain masking
    follows CW-BASS (Tarubinga et al., IJCNN 2025).

    The returned coverage is the fraction of pixels that passed the
    threshold. It is logged during training because it is the quantity that
    the threshold analysis for research question 3 is built on: a high
    threshold gives accurate pseudo-labels on very few pixels, a low one
    gives many noisy ones.

    Args:
        logits (torch.Tensor): student output, shape (N, C, H, W).
        pseudo_target (torch.Tensor): teacher class IDs, shape (N, H, W).
        confidence (torch.Tensor): teacher max probability, shape (N, H, W).
        threshold (float or torch.Tensor): scalar threshold, or one value per
            class of shape (C,) for the class-wise variant.
        class_weights (torch.Tensor or None): per-class weights.
        ignore_index (int): label value to leave out.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: the scalar loss and the coverage.
    """
    valid = (pseudo_target != ignore_index)

    if torch.is_tensor(threshold) and threshold.dim() > 0:
        # One threshold per class: look up the threshold of the class the
        # teacher predicted at each pixel.
        safe_target = torch.where(valid, pseudo_target, torch.zeros_like(pseudo_target))
        per_pixel_threshold = threshold.to(logits.device)[safe_target]
    else:
        per_pixel_threshold = threshold

    keep = valid & (confidence >= per_pixel_threshold)
    coverage = keep.float().mean()

    if keep.sum() == 0:
        # Nothing passed the threshold. Return a zero that still carries a
        # gradient path, so the training step does not crash.
        return logits.sum() * 0.0, coverage

    per_pixel_loss = F.cross_entropy(
        logits, torch.where(keep, pseudo_target, torch.full_like(pseudo_target, ignore_index)),
        weight=class_weights, ignore_index=ignore_index, reduction="none",
    )
    weighted = per_pixel_loss * confidence.detach()
    return weighted[keep].mean(), coverage


def boundary_loss(boundary_logits, boundary_target, valid_mask, max_pos_weight=10.0):
    """
    Loss for the auxiliary boundary head: weighted BCE plus Dice.

    Boundary pixels are a small minority of every image, so a plain binary
    cross-entropy is minimised by predicting "no boundary" everywhere. Two
    things counter that: the positive class is weighted by the ratio of
    non-boundary to boundary pixels in the batch (capped, so a batch with
    almost no boundary does not blow the loss up), and a Dice term is added,
    which only rewards overlap with the true boundary.

    Args:
        boundary_logits (torch.Tensor): head output, shape (N, 1, H, W).
        boundary_target (torch.Tensor): 0/1 boundary map, shape (N, 1, H, W).
        valid_mask (torch.Tensor): 1 where the loss counts, same shape.
        max_pos_weight (float): cap on the weight of boundary pixels.

    Returns:
        torch.Tensor: the scalar loss; zero if the batch has no valid pixel.
    """
    boundary_logits = boundary_logits.float()
    num_valid = valid_mask.sum()
    if num_valid == 0:
        return boundary_logits.sum() * 0.0

    positives = (boundary_target * valid_mask).sum()
    negatives = num_valid - positives
    pos_weight = (negatives / positives.clamp_min(1.0)).clamp(max=max_pos_weight)

    bce = F.binary_cross_entropy_with_logits(
        boundary_logits, boundary_target, pos_weight=pos_weight, reduction="none"
    )
    bce = (bce * valid_mask).sum() / num_valid

    probability = torch.sigmoid(boundary_logits) * valid_mask
    target = boundary_target * valid_mask
    intersection = (probability * target).sum()
    dice = 1.0 - (2.0 * intersection + 1.0) / (probability.sum() + target.sum() + 1.0)
    return bce + dice


def margin_penalty(logits, target=None, margin=10.0, ignore_index=IGNORE_INDEX):
    """
    Margin-based label smoothing penalty (MbLS).

    Plain cross-entropy keeps pushing the winning logit away from the others
    even after a pixel is classified correctly, which is how a network that
    sees the same 85 images hundreds of times becomes overconfident. MbLS
    (Murugesan et al., "Calibrating segmentation networks with margin-based
    label smoothing", Medical Image Analysis 87, 2023) adds a hinge on the gap
    between the largest logit and every other logit: gaps below `margin` are
    free, larger gaps are penalised. This limits overconfidence without
    changing which class wins.

    Args:
        logits (torch.Tensor): raw output, (N, C, H, W).
        target (torch.Tensor or None): labels (N, H, W); pixels equal to
            `ignore_index` are left out. None uses every pixel.
        margin (float): allowed logit gap before the penalty starts.
        ignore_index (int): label value to leave out.

    Returns:
        torch.Tensor: scalar penalty, averaged over pixels and classes.
    """
    logits = logits.float()
    gap = logits.max(dim=1, keepdim=True).values - logits
    penalty = torch.relu(gap - margin).mean(dim=1)
    if target is not None:
        valid = target != ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0
        return penalty[valid].mean()
    return penalty.mean()
