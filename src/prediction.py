from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.errors import PredictionError
from src.model_loader import ModelBundle
from src.preprocessing import normalize_gray, resize_gray


@dataclass(frozen=True)
class SegmentationPrediction:
    probability: np.ndarray
    mask: np.ndarray
    threshold: float


@dataclass(frozen=True)
class ClassificationPrediction:
    class_index: int
    class_name: str
    confidence: float
    probabilities: tuple[float, ...]
    class_names: tuple[str, ...]


def _prepare_tensor(bundle: ModelBundle, gray8: np.ndarray) -> torch.Tensor:
    image = resize_gray(gray8, bundle.input_size)
    values = normalize_gray(image, bundle.normalization)
    tensor = torch.from_numpy(values[None, None, ...]).float().to(bundle.device)
    return tensor


def predict_segmentation(
    bundle: ModelBundle, gray8: np.ndarray, threshold: float | None = None
) -> SegmentationPrediction:
    if bundle.task != "segmentation":
        raise PredictionError("The loaded model is not a segmentation model")
    cutoff = bundle.threshold if threshold is None else float(threshold)
    if not 0.0 <= cutoff <= 1.0:
        raise PredictionError("threshold must be between 0 and 1")
    tensor = _prepare_tensor(bundle, gray8)
    try:
        with torch.no_grad():
            logits = bundle.model(tensor)
            probability = torch.sigmoid(logits).squeeze().cpu().numpy()
    except (RuntimeError, ValueError) as exc:
        raise PredictionError(f"Segmentation inference failed: {exc}") from exc
    probability = np.asarray(probability, dtype=np.float32)
    return SegmentationPrediction(
        probability=probability,
        mask=probability >= cutoff,
        threshold=cutoff,
    )


def predict_classification(
    bundle: ModelBundle, gray8: np.ndarray
) -> ClassificationPrediction:
    if bundle.task != "classification":
        raise PredictionError("The loaded model is not a classification model")
    tensor = _prepare_tensor(bundle, gray8)
    try:
        with torch.no_grad():
            logits = bundle.model(tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    except (RuntimeError, ValueError) as exc:
        raise PredictionError(f"Classification inference failed: {exc}") from exc
    values = np.asarray(probabilities, dtype=np.float32)
    index = int(np.argmax(values))
    return ClassificationPrediction(
        class_index=index,
        class_name=bundle.class_names[index],
        confidence=float(values[index]),
        probabilities=tuple(float(v) for v in values),
        class_names=bundle.class_names,
    )
