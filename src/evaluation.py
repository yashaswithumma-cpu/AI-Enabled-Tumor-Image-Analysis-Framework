from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.errors import MetricsError


@dataclass(frozen=True)
class BinaryMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    dice: float
    iou: float
    specificity: float
    support: int
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "dice": self.dice,
            "iou": self.iou,
            "specificity": self.specificity,
            "support": self.support,
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "true_negative": self.true_negative,
            "false_negative": self.false_negative,
        }


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    labels: tuple[str, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]
    per_class: dict[str, dict[str, float | int]]
    support: int

    def as_dict(self) -> dict[str, object]:
        return {
            "accuracy": self.accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "labels": list(self.labels),
            "confusion_matrix": [list(row) for row in self.confusion_matrix],
            "per_class": self.per_class,
            "support": self.support,
        }


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def evaluate_segmentation(
    prediction: np.ndarray, ground_truth: np.ndarray, threshold: float = 0.5
) -> BinaryMetrics:
    pred = np.asarray(prediction)
    target = np.asarray(ground_truth)
    if pred.shape != target.shape:
        raise MetricsError(
            f"Prediction shape {pred.shape} does not match ground truth shape {target.shape}."
        )
    if not 0.0 <= threshold <= 1.0:
        raise MetricsError("threshold must be between 0 and 1")
    if np.issubdtype(pred.dtype, np.floating):
        pred_bool = np.nan_to_num(pred, nan=0.0) >= threshold
    else:
        pred_bool = pred.astype(bool)
    target_bool = target.astype(bool)

    tp = int(np.count_nonzero(pred_bool & target_bool))
    fp = int(np.count_nonzero(pred_bool & ~target_bool))
    tn = int(np.count_nonzero(~pred_bool & ~target_bool))
    fn = int(np.count_nonzero(~pred_bool & target_bool))
    total = tp + fp + tn + fn
    if total == 0:
        raise MetricsError("No pixels were supplied for metric calculation.")

    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = _safe_ratio(2 * precision * recall, precision + recall)
    return BinaryMetrics(
        accuracy=_safe_ratio(tp + tn, total),
        precision=precision,
        recall=recall,
        f1=f1,
        dice=_safe_ratio(2 * tp, 2 * tp + fp + fn),
        iou=_safe_ratio(tp, tp + fp + fn),
        specificity=_safe_ratio(tn, tn + fp),
        support=int(np.count_nonzero(target_bool)),
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
    )


def evaluate_classification(
    y_true: np.ndarray | list[object],
    y_pred: np.ndarray | list[object],
    labels: list[str] | tuple[str, ...],
) -> ClassificationMetrics:
    true_values = list(y_true)
    pred_values = list(y_pred)
    label_list = list(labels)
    if len(true_values) != len(pred_values):
        raise MetricsError("Ground-truth and prediction counts do not match.")
    if not true_values:
        raise MetricsError("No classification samples were supplied.")
    if not label_list or len(set(label_list)) != len(label_list):
        raise MetricsError("labels must be a non-empty list of unique names.")

    lookup = {label: idx for idx, label in enumerate(label_list)}
    numeric_labels = all(isinstance(v, (int, np.integer)) for v in true_values + pred_values)
    if numeric_labels and all(0 <= int(v) < len(label_list) for v in true_values + pred_values):
        true_idx = [int(v) for v in true_values]
        pred_idx = [int(v) for v in pred_values]
    else:
        try:
            true_idx = [lookup[v] if isinstance(v, str) else lookup[str(v)] for v in true_values]
            pred_idx = [lookup[v] if isinstance(v, str) else lookup[str(v)] for v in pred_values]
        except KeyError as exc:
            raise MetricsError(f"Unknown class label in evaluation data: {exc}") from exc

    size = len(label_list)
    matrix = np.zeros((size, size), dtype=np.int64)
    for t, p in zip(true_idx, pred_idx):
        matrix[t, p] += 1

    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total)
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    per_class: dict[str, dict[str, float | int]] = {}
    for idx, label in enumerate(label_list):
        tp = int(matrix[idx, idx])
        fp = int(matrix[:, idx].sum() - tp)
        fn = int(matrix[idx, :].sum() - tp)
        support = int(matrix[idx, :].sum())
        precision = _safe_ratio(tp, tp + fp)
        recall = _safe_ratio(tp, tp + fn)
        f1 = _safe_ratio(2 * precision * recall, precision + recall)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    return ClassificationMetrics(
        accuracy=accuracy,
        macro_precision=float(np.mean(precisions)),
        macro_recall=float(np.mean(recalls)),
        macro_f1=float(np.mean(f1s)),
        labels=tuple(label_list),
        confusion_matrix=tuple(tuple(int(v) for v in row) for row in matrix),
        per_class=per_class,
        support=total,
    )
