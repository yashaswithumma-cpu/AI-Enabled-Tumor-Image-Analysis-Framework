from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.preprocessing import PreprocessingResult, as_uint8


def create_overlay(
    base_gray8: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (255, 70, 70),
    alpha: float = 0.45,
) -> np.ndarray:
    base = as_uint8(base_gray8)
    if base.ndim != 2:
        raise ValueError("base_gray8 must be a 2D grayscale array")
    selected = np.asarray(mask).astype(bool)
    if selected.shape != base.shape:
        raise ValueError("mask must have the same shape as the base image")
    rgb = np.dstack([base, base, base]).astype(np.float32)
    tint = np.array(color, dtype=np.float32)
    rgb[selected] = rgb[selected] * (1.0 - alpha) + tint * alpha
    return np.clip(rgb, 0, 255).astype(np.uint8)


def make_preprocessing_figure(result: PreprocessingResult) -> plt.Figure:
    panels = [
        ("Original grayscale", result.original_gray8),
        ("Resized", result.resized8),
        ("Denoised", result.denoised8),
        ("Contrast enhanced", result.enhanced8),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 3.6))
    for ax, (title, image) in zip(axes, panels):
        ax.imshow(as_uint8(image), cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    return fig


def make_analysis_figure(
    preprocessed: PreprocessingResult,
    mask: np.ndarray | None = None,
    mask_title: str = "Segmentation mask",
    overlay_title: str = "Overlay",
    overlay_color: tuple[int, int, int] = (255, 70, 70),
    alpha: float = 0.45,
) -> plt.Figure:
    base = preprocessed.enhanced8
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    axes[0].imshow(preprocessed.original_gray8, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original")
    axes[1].imshow(base, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Preprocessed")

    if mask is None:
        axes[2].imshow(base, cmap="gray", vmin=0, vmax=255)
        axes[2].set_title("Mask unavailable")
        axes[3].imshow(base, cmap="gray", vmin=0, vmax=255)
        axes[3].set_title("Overlay unavailable")
    else:
        selected = np.asarray(mask).astype(bool)
        if selected.shape != base.shape:
            raise ValueError("mask must match the preprocessed image shape")
        display_mask = np.where(selected, 255, 0).astype(np.uint8)
        axes[2].imshow(display_mask, cmap="gray", vmin=0, vmax=255)
        axes[2].set_title(mask_title)
        axes[3].imshow(create_overlay(base, selected, overlay_color, alpha))
        axes[3].set_title(overlay_title)

    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    return fig


def make_probability_figure(class_names: list[str], probabilities: np.ndarray) -> plt.Figure:
    values = np.asarray(probabilities, dtype=float)
    if len(class_names) != len(values):
        raise ValueError("class names and probabilities must have the same length")
    order = np.argsort(values)[::-1]
    fig, ax = plt.subplots(figsize=(7, max(2.2, 0.55 * len(class_names))))
    ax.barh([class_names[i] for i in order], values[order], color="#4C78A8")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Experimental confidence")
    ax.set_title("Classifier output (not a diagnosis)")
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def make_metric_bar_figure(metrics: dict[str, float]) -> plt.Figure:
    usable = {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and 0.0 <= float(value) <= 1.0
    }
    if not usable:
        raise ValueError("At least one normalized metric value is required")
    names = list(usable)
    values = [usable[name] for name in names]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bars = ax.bar(names, values, color="#14B8A6")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Measured evaluation metrics")
    ax.grid(axis="y", alpha=0.2)
    ax.set_xticks(range(len(names)), labels=names, rotation=25, ha="right")
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    return fig
