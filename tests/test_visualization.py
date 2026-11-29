from __future__ import annotations

import numpy as np
import pytest

from src.config import AppConfig
from src.preprocessing import preprocess_image
from src.visualization import create_overlay, make_analysis_figure, make_preprocessing_figure, make_probability_figure


def test_overlay_shape_and_tint(gray_image: np.ndarray) -> None:
    mask = np.zeros_like(gray_image, dtype=bool)
    mask[10:20, 10:20] = True
    overlay = create_overlay(gray_image, mask, color=(255, 0, 0), alpha=1.0)
    assert overlay.shape == (64, 64, 3)
    assert np.array_equal(overlay[12, 12], np.array([255, 0, 0], dtype=np.uint8))
    assert np.array_equal(overlay[0, 0], np.array([gray_image[0, 0]] * 3))


def test_overlay_rejects_shape_mismatch(gray_image: np.ndarray) -> None:
    with pytest.raises(ValueError):
        create_overlay(gray_image, np.zeros((8, 8), dtype=bool))


def test_figures_can_be_created(gray_image: np.ndarray, config: AppConfig) -> None:
    result = preprocess_image(gray_image, config.preprocessing)
    assert make_preprocessing_figure(result) is not None
    assert make_analysis_figure(result) is not None
    mask = np.zeros((64, 64), dtype=bool)
    assert make_analysis_figure(result, mask) is not None
    assert make_probability_figure(["a", "b"], np.array([0.6, 0.4])) is not None
