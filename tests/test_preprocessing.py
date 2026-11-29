from __future__ import annotations

import numpy as np
from dataclasses import replace

from src.config import AppConfig
from src.preprocessing import (
    as_uint8,
    demo_heuristic_highlight,
    normalize_gray,
    preprocess_image,
    prepare_mask,
    resize_gray,
)


def test_preprocessing_pipeline_shapes_and_ranges(gray_image: np.ndarray, config: AppConfig) -> None:
    result = preprocess_image(gray_image, config.preprocessing)
    assert result.model_input.shape == (64, 64)
    assert result.enhanced8.shape == (64, 64)
    assert float(result.model_input.min()) >= 0.0
    assert float(result.model_input.max()) <= 1.0


def test_resize_and_mask_use_expected_interpolation(gray_image: np.ndarray) -> None:
    assert resize_gray(gray_image, 32).shape == (32, 32)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:20, 10:20] = 255
    prepared = prepare_mask(mask, 32)
    assert prepared.shape == (32, 32)
    assert bool(prepared[5, 5])


def test_zscore_normalization_has_zero_mean(gray_image: np.ndarray) -> None:
    values = normalize_gray(gray_image, "zscore")
    assert abs(float(values.mean())) < 1e-5


def test_as_uint8_handles_constant_array() -> None:
    result = as_uint8(np.full((4, 4), 7, dtype=np.int16))
    assert result.dtype == np.uint8
    assert int(result.max()) == 0


def test_optional_steps_do_not_change_shape(gray_image: np.ndarray, config: AppConfig) -> None:
    settings = replace(config.preprocessing, denoise=False, contrast=False)
    result = preprocess_image(gray_image, settings)
    assert np.array_equal(result.resized8, result.enhanced8)


def test_demo_heuristic_is_deterministic(gray_image: np.ndarray) -> None:
    first = demo_heuristic_highlight(gray_image)
    second = demo_heuristic_highlight(gray_image)
    assert first.shape == gray_image.shape
    assert np.array_equal(first, second)
