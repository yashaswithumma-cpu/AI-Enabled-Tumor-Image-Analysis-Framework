from __future__ import annotations

import numpy as np
import pytest

from src.errors import MetricsError
from src.evaluation import evaluate_classification, evaluate_segmentation


def test_perfect_segmentation_metrics() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:5, 2:5] = True
    metrics = evaluate_segmentation(mask, mask)
    assert metrics.accuracy == 1.0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0
    assert metrics.dice == 1.0
    assert metrics.iou == 1.0


def test_segmentation_probability_threshold() -> None:
    prediction = np.full((4, 4), 0.7, dtype=np.float32)
    target = np.ones((4, 4), dtype=bool)
    metrics = evaluate_segmentation(prediction, target, threshold=0.5)
    assert metrics.true_positive == 16
    assert metrics.false_positive == 0
    assert metrics.dice == 1.0


def test_segmentation_shape_mismatch_raises() -> None:
    with pytest.raises(MetricsError):
        evaluate_segmentation(np.zeros((4, 4)), np.zeros((5, 5)))


def test_classification_metrics() -> None:
    truth = ["a", "a", "b", "b"]
    prediction = ["a", "b", "b", "b"]
    metrics = evaluate_classification(truth, prediction, ["a", "b"])
    assert metrics.accuracy == 0.75
    assert metrics.confusion_matrix == ((1, 1), (0, 2))
    assert metrics.per_class["b"]["precision"] == pytest.approx(2 / 3)
    assert metrics.macro_f1 > 0.0


def test_classification_unknown_label_raises() -> None:
    with pytest.raises(MetricsError):
        evaluate_classification(["a"], ["c"], ["a", "b"])
