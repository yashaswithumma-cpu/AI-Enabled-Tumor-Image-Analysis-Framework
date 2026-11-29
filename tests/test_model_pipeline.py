from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.errors import ModelLoadError, PredictionError
from src.model_loader import load_model_bundle
from src.prediction import predict_classification, predict_segmentation


def test_load_segmentation_checkpoint(segmentation_checkpoint: Path) -> None:
    bundle = load_model_bundle(segmentation_checkpoint)
    assert bundle.task == "segmentation"
    assert bundle.input_size == 64
    assert bundle.model.training is False


def test_load_classification_checkpoint(classification_checkpoint: Path) -> None:
    bundle = load_model_bundle(classification_checkpoint)
    assert bundle.task == "classification"
    assert bundle.class_names == ("class_a", "class_b")


def test_missing_checkpoint_raises(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="not found"):
        load_model_bundle(tmp_path / "missing.pt")


def test_invalid_checkpoint_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    torch.save({"format_version": 99}, path)
    with pytest.raises(ModelLoadError):
        load_model_bundle(path)


def test_segmentation_prediction_shape(segmentation_checkpoint: Path) -> None:
    bundle = load_model_bundle(segmentation_checkpoint)
    image = np.random.default_rng(1).integers(0, 255, (80, 80), dtype=np.uint8)
    prediction = predict_segmentation(bundle, image)
    assert prediction.probability.shape == (64, 64)
    assert prediction.mask.shape == (64, 64)
    assert prediction.mask.dtype == np.bool_


def test_classification_prediction(classification_checkpoint: Path) -> None:
    bundle = load_model_bundle(classification_checkpoint)
    image = np.random.default_rng(2).integers(0, 255, (64, 64), dtype=np.uint8)
    prediction = predict_classification(bundle, image)
    assert prediction.class_name in bundle.class_names
    assert 0.0 <= prediction.confidence <= 1.0
    assert len(prediction.probabilities) == 2


def test_wrong_task_prediction_raises(
    segmentation_checkpoint: Path, classification_checkpoint: Path
) -> None:
    segmentation_bundle = load_model_bundle(segmentation_checkpoint)
    classification_bundle = load_model_bundle(classification_checkpoint)
    image = np.zeros((64, 64), dtype=np.uint8)
    with pytest.raises(PredictionError):
        predict_classification(segmentation_bundle, image)
    with pytest.raises(PredictionError):
        predict_segmentation(classification_bundle, image)
