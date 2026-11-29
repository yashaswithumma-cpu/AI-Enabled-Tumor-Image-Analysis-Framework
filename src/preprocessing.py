from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PreprocessingResult:
    original_gray8: np.ndarray
    resized8: np.ndarray
    denoised8: np.ndarray
    enhanced8: np.ndarray
    model_input: np.ndarray
    settings: object


def as_uint8(array: np.ndarray) -> np.ndarray:
    data = np.asarray(array)
    if data.size == 0:
        raise ValueError("cannot convert an empty array to uint8")
    if data.dtype == np.uint8:
        return data.copy()
    finite = np.nan_to_num(data.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    low, high = float(np.min(finite)), float(np.max(finite))
    if high <= low:
        return np.zeros(data.shape, dtype=np.uint8)
    scaled = (finite - low) * (255.0 / (high - low))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def to_grayscale(array: np.ndarray) -> np.ndarray:
    data = np.asarray(array)
    if data.ndim == 2:
        return as_uint8(data)
    if data.ndim == 3:
        if data.shape[2] == 4:
            data = data[..., :3]
        if data.shape[2] == 3:
            return cv2.cvtColor(as_uint8(data), cv2.COLOR_RGB2GRAY)
        if data.shape[2] == 1:
            return as_uint8(data[..., 0])
    raise ValueError(f"unsupported image shape: {data.shape}")


def resize_gray(image: np.ndarray, size: int) -> np.ndarray:
    interpolation = cv2.INTER_AREA if max(image.shape) > size else cv2.INTER_CUBIC
    return cv2.resize(as_uint8(image), (size, size), interpolation=interpolation)


def denoise_gray(image: np.ndarray, strength: int = 7) -> np.ndarray:
    return cv2.fastNlMeansDenoising(as_uint8(image), None, float(strength), 7, 21)


def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
    return clahe.apply(as_uint8(image))


def normalize_gray(image: np.ndarray, mode: str = "minmax") -> np.ndarray:
    data = as_uint8(image).astype(np.float32) / 255.0
    if mode == "minmax":
        return data
    if mode == "zscore":
        return (data - float(data.mean())) / (float(data.std()) + 1e-6)
    raise ValueError(f"unsupported normalization mode: {mode}")


def preprocess_image(gray8: np.ndarray, settings: object) -> PreprocessingResult:
    original = as_uint8(gray8)
    resized = resize_gray(original, int(settings.image_size))
    denoised = denoise_gray(resized, int(settings.denoise_h)) if settings.denoise else resized.copy()
    enhanced = enhance_contrast(denoised, settings.clip_limit) if settings.contrast else denoised.copy()
    return PreprocessingResult(
        original_gray8=original,
        resized8=resized,
        denoised8=denoised,
        enhanced8=enhanced,
        model_input=normalize_gray(enhanced, settings.normalization),
        settings=settings,
    )


def prepare_mask(mask: np.ndarray, size: int) -> np.ndarray:
    binary = as_uint8(mask) > 0
    resized = cv2.resize(binary.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    return resized.astype(bool)


def demo_heuristic_highlight(image: np.ndarray, percentile: float = 90.0) -> np.ndarray:
    work = as_uint8(image)
    threshold = float(np.percentile(work, percentile))
    candidate = (work >= threshold).astype(np.uint8) * 255
    kernel = np.ones((5, 5), dtype=np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)
    return candidate.astype(bool)
