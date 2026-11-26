"""
metrics.py

Evaluation metrics for the CMP Facade experiments.

Everything is built from one confusion matrix that is accumulated over the
whole split, because that is how mIoU is normally reported for segmentation.
Averaging a per-image mIoU instead gives a different and usually lower number,
since an image that does not contain a class still counts for it. Duran et
al. (2025) report both on this dataset, 0.52 dataset-level against 0.44
per-image, which shows how far apart they can be. This project reports the
dataset-level number and says so in the paper.

Provided here:

* `ConfusionMatrixMeter`: accumulate predictions, then read off mIoU,
  per-class IoU, Dice and pixel accuracy.
* `boundary_f1`: the BF score, which asks how well the predicted class
  boundaries line up with the true ones within a few pixels. It matters for
  facades because windows and sills are rectangular, so a prediction can have
  a good IoU while its edges are visibly ragged.
* `expected_calibration_error`: how far the model's confidence is from its
  accuracy. This is cheap to compute and directly relevant to the threshold
  study: if the model is overconfident, a threshold of 0.9 still lets wrong
  pseudo-labels through.
"""

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

IGNORE_INDEX = 255


class ConfusionMatrixMeter:
    """
    Accumulate a confusion matrix over a dataset and derive metrics from it.

    Rows are the true class, columns the predicted class, so entry (i, j)
    counts pixels of class i that were predicted as class j. Pixels labelled
    255 are skipped.
    """

    def __init__(self, num_classes, ignore_index=IGNORE_INDEX):
        """
        Args:
            num_classes (int): number of classes, 12 here.
            ignore_index (int): label value to skip.
        """
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, prediction, target):
        """
        Add one batch of predictions to the matrix.

        Args:
            prediction (torch.Tensor or numpy.ndarray): predicted class IDs.
            target (torch.Tensor or numpy.ndarray): true class IDs.
        """
        if torch.is_tensor(prediction):
            prediction = prediction.detach().cpu().numpy()
        if torch.is_tensor(target):
            target = target.detach().cpu().numpy()
        prediction = prediction.ravel()
        target = target.ravel()

        valid = target != self.ignore_index
        prediction, target = prediction[valid], target[valid]

        # One bincount over (true * C + predicted) is far faster than looping.
        index = target.astype(np.int64) * self.num_classes + prediction.astype(np.int64)
        counts = np.bincount(index, minlength=self.num_classes ** 2)
        self.matrix += counts.reshape(self.num_classes, self.num_classes)

    def per_class_iou(self):
        """
        Intersection over union for each class.

        Returns:
            numpy.ndarray: IoU per class; NaN for a class that is absent from
            both the labels and the predictions, so it can be left out of the
            mean instead of counting as zero.
        """
        true_positive = np.diag(self.matrix).astype(np.float64)
        actual = self.matrix.sum(axis=1)
        predicted = self.matrix.sum(axis=0)
        union = actual + predicted - true_positive
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0, true_positive / union, np.nan)
        return iou

    def per_class_dice(self):
        """
        Dice coefficient (F1 score) for each class.

        Returns:
            numpy.ndarray: Dice per class, NaN for absent classes.
        """
        true_positive = np.diag(self.matrix).astype(np.float64)
        actual = self.matrix.sum(axis=1)
        predicted = self.matrix.sum(axis=0)
        total = actual + predicted
        with np.errstate(divide="ignore", invalid="ignore"):
            dice = np.where(total > 0, 2.0 * true_positive / total, np.nan)
        return dice

    def per_class_precision(self):
        """
        Precision of each class: correct pixels over all pixels predicted as it.

        Returns:
            np.ndarray: shape (C,); NaN for a class that was never predicted.
        """
        true_positive = np.diag(self.matrix).astype(np.float64)
        predicted = self.matrix.sum(axis=0).astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(predicted > 0, true_positive / predicted, np.nan)

    def per_class_recall(self):
        """
        Recall of each class: correct pixels over all pixels that truly are it.

        Returns:
            np.ndarray: shape (C,); NaN for a class absent from the targets.
        """
        true_positive = np.diag(self.matrix).astype(np.float64)
        actual = self.matrix.sum(axis=1).astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(actual > 0, true_positive / actual, np.nan)

    def frequency_weighted_iou(self):
        """
        IoU of each class weighted by how many pixels the class covers.

        This is the score that large classes dominate, so reporting it next to
        mIoU shows how much of the gap between the two comes from small classes.

        Returns:
            float: the frequency-weighted IoU.
        """
        iou = np.nan_to_num(self.per_class_iou(), nan=0.0)
        weight = self.matrix.sum(axis=1) / max(self.matrix.sum(), 1)
        return float((weight * iou).sum())

    def mean_iou(self):
        """Return the mean IoU over the classes that are present."""
        return float(np.nanmean(self.per_class_iou()))

    def mean_dice(self):
        """Return the mean Dice over the classes that are present."""
        return float(np.nanmean(self.per_class_dice()))

    def pixel_accuracy(self):
        """Return the fraction of labelled pixels that were classified right."""
        total = self.matrix.sum()
        return float(np.diag(self.matrix).sum() / total) if total else 0.0

    def normalized_matrix(self):
        """
        Return the confusion matrix with each row scaled to sum to one.

        Row normalisation is what the paper's heatmap should show: it answers
        "when the truth was molding, what did the model say?", which is the
        question the class-wise analysis asks.

        Returns:
            numpy.ndarray: matrix of shape (C, C) with rows summing to 1.
        """
        row_sums = self.matrix.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(row_sums > 0, self.matrix / row_sums, 0.0)


def class_boundary(mask, class_id):
    """
    Find the outline of one class in a mask.

    A pixel is on the boundary when it belongs to the class and at least one
    of its four neighbours does not. Comparing shifted copies of the array is
    much faster than a morphological operation and gives the same result.

    The array is padded by repeating its edge, so that a region running off
    the side of the image is not treated as having an outline there. Counting
    the image border would hand a free match to every class that touches it,
    which on facade images means the large classes in almost every picture.

    Args:
        mask (numpy.ndarray): 2-D array of class IDs.
        class_id (int): the class whose outline is wanted.

    Returns:
        numpy.ndarray: boolean array, True on the outline.
    """
    region = mask == class_id
    if not region.any():
        return np.zeros_like(region, dtype=bool)

    padded = np.pad(region, 1, mode="edge")
    interior = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1] & padded[2:, 1:-1]
        & padded[1:-1, :-2] & padded[1:-1, 2:]
    )
    return region & ~interior


def boundary_f1(prediction, target, num_classes, tolerance=2,
                ignore_index=IGNORE_INDEX):
    """
    Boundary F1 score, averaged over the classes present in the image.

    For each class, precision is the share of predicted boundary pixels that
    lie within `tolerance` pixels of a true boundary, and recall is the share
    of true boundary pixels that have a predicted one nearby. The distance is
    computed once per class with a distance transform.

    Args:
        prediction (numpy.ndarray): predicted class IDs, 2-D.
        target (numpy.ndarray): true class IDs, 2-D.
        num_classes (int): number of classes.
        tolerance (int): how many pixels of slack to allow, 2 by default.
        ignore_index (int): label value to skip.

    Returns:
        tuple[float, numpy.ndarray]: the mean BF score over present classes,
        and the per-class scores with NaN where a class has no boundary in
        either the prediction or the label.
    """
    valid = target != ignore_index
    scores = np.full(num_classes, np.nan, dtype=np.float64)

    for class_id in range(num_classes):
        true_boundary = class_boundary(target, class_id) & valid
        pred_boundary = class_boundary(prediction, class_id) & valid
        if not true_boundary.any() and not pred_boundary.any():
            continue
        if not true_boundary.any() or not pred_boundary.any():
            scores[class_id] = 0.0
            continue

        # Distance from every pixel to the nearest boundary pixel of that set.
        distance_to_true = distance_transform_edt(~true_boundary)
        distance_to_pred = distance_transform_edt(~pred_boundary)

        precision = (distance_to_true[pred_boundary] <= tolerance).mean()
        recall = (distance_to_pred[true_boundary] <= tolerance).mean()
        if precision + recall > 0:
            scores[class_id] = 2 * precision * recall / (precision + recall)
        else:
            scores[class_id] = 0.0

    mean_score = float(np.nanmean(scores)) if not np.all(np.isnan(scores)) else float("nan")
    return mean_score, scores


class BoundaryF1Meter:
    """
    Average the boundary F1 score over a whole split.

    The score is computed per image and then averaged, because a boundary is
    only defined within one image. Per-class sums are kept as well so the
    paper can report which classes have ragged edges.
    """

    def __init__(self, num_classes, tolerance=2, ignore_index=IGNORE_INDEX):
        """
        Args:
            num_classes (int): number of classes.
            tolerance (int): slack in pixels.
            ignore_index (int): label value to skip.
        """
        self.num_classes = num_classes
        self.tolerance = tolerance
        self.ignore_index = ignore_index
        self.class_sum = np.zeros(num_classes, dtype=np.float64)
        self.class_count = np.zeros(num_classes, dtype=np.int64)
        self.image_scores = []

    def update(self, prediction, target):
        """
        Add one image.

        Args:
            prediction (torch.Tensor or numpy.ndarray): predicted class IDs, 2-D.
            target (torch.Tensor or numpy.ndarray): true class IDs, 2-D.
        """
        if torch.is_tensor(prediction):
            prediction = prediction.detach().cpu().numpy()
        if torch.is_tensor(target):
            target = target.detach().cpu().numpy()

        mean_score, scores = boundary_f1(
            prediction, target, self.num_classes, self.tolerance, self.ignore_index
        )
        if not np.isnan(mean_score):
            self.image_scores.append(mean_score)
        present = ~np.isnan(scores)
        self.class_sum[present] += scores[present]
        self.class_count[present] += 1

    def mean(self):
        """Return the boundary F1 averaged over images."""
        return float(np.mean(self.image_scores)) if self.image_scores else float("nan")

    def per_class(self):
        """
        Return the boundary F1 averaged per class.

        Returns:
            numpy.ndarray: per-class scores, NaN for classes never seen.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.class_count > 0,
                            self.class_sum / np.maximum(self.class_count, 1), np.nan)


def expected_calibration_error(confidence, correct, num_bins=15):
    """
    Measure the gap between how confident the model is and how often it is right.

    Pixels are placed into confidence bins; in each bin the mean confidence is
    compared with the share that were actually correct, and the differences
    are averaged weighted by bin size. A well calibrated model scores near 0.
    Modern networks are typically overconfident (Guo et al., ICML 2017), which
    is the reason a fixed confidence threshold can admit wrong pseudo-labels.

    Args:
        confidence (numpy.ndarray): predicted probability of the chosen class.
        correct (numpy.ndarray): boolean, whether that choice was right.
        num_bins (int): number of confidence bins.

    Returns:
        float: the expected calibration error.
    """
    confidence = np.asarray(confidence).ravel()
    correct = np.asarray(correct).ravel().astype(np.float64)
    if confidence.size == 0:
        return float("nan")

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    error = 0.0
    for i in range(num_bins):
        lower, upper = edges[i], edges[i + 1]
        in_bin = (confidence > lower) & (confidence <= upper)
        if not in_bin.any():
            continue
        weight = in_bin.mean()
        error += weight * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(error)
