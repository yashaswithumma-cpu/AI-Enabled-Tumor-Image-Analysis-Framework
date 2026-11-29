from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from src.config import AppConfig, PreprocessingConfig
from src.models import ClassifierConfig, SmallCNN, UNet, UNetConfig

torch.set_num_threads(1)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig(preprocessing=PreprocessingConfig(image_size=64), max_upload_bytes=1048576)


@pytest.fixture
def gray_image() -> np.ndarray:
    rng = np.random.default_rng(7)
    base = np.linspace(20, 220, 64 * 64, dtype=np.float32).reshape(64, 64)
    return np.clip(base + rng.normal(0, 12, (64, 64)), 0, 255).astype(np.uint8)


@pytest.fixture
def png_bytes(gray_image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(gray_image, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def save_checkpoint(path: Path, task: str) -> Path:
    if task == "segmentation":
        model = UNet(UNetConfig(base_channels=4, depth=2))
        model_config = {
            "in_channels": 1,
            "out_channels": 1,
            "base_channels": 4,
            "depth": 2,
        }
        class_names: list[str] = []
    else:
        model = SmallCNN(ClassifierConfig(num_classes=2, base_channels=4))
        model_config = {
            "in_channels": 1,
            "num_classes": 2,
            "base_channels": 4,
            "dropout": 0.25,
        }
        class_names = ["class_a", "class_b"]
    checkpoint = {
        "format_version": 1,
        "task": task,
        "state_dict": model.state_dict(),
        "model_config": model_config,
        "input_size": 64,
        "normalization": "minmax",
        "threshold": 0.5,
        "class_names": class_names,
        "training": {"epochs": 0, "clinical_validation": False},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return path


@pytest.fixture
def segmentation_checkpoint(tmp_path: Path) -> Path:
    return save_checkpoint(tmp_path / "segmentation.pt", "segmentation")


@pytest.fixture
def classification_checkpoint(tmp_path: Path) -> Path:
    return save_checkpoint(tmp_path / "classification.pt", "classification")


def create_segmentation_files(root: Path, count: int = 2) -> tuple[Path, Path, Path, Path]:
    image_dir = root / "images"
    mask_dir = root / "masks"
    val_image_dir = root / "val_images"
    val_mask_dir = root / "val_masks"
    for directory in (image_dir, mask_dir, val_image_dir, val_mask_dir):
        directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    for index in range(count):
        image = rng.integers(0, 255, (64, 64), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[20:40, 20:40] = 255
        cv2.imwrite(str(image_dir / f"img_{index:02d}.png"), image)
        cv2.imwrite(str(mask_dir / f"img_{index:02d}_mask.png"), mask)
        cv2.imwrite(str(val_image_dir / f"val_{index:02d}.png"), image)
        cv2.imwrite(str(val_mask_dir / f"val_{index:02d}_mask.png"), mask)
    return image_dir, mask_dir, val_image_dir, val_mask_dir


def create_classification_files(root: Path, count: int = 2) -> tuple[Path, Path]:
    train_dir = root / "train"
    val_dir = root / "val"
    rng = np.random.default_rng(13)
    for base in (train_dir, val_dir):
        for label in ("class_a", "class_b"):
            folder = base / label
            folder.mkdir(parents=True, exist_ok=True)
            for index in range(count):
                image = rng.integers(0, 255, (64, 64), dtype=np.uint8)
                cv2.imwrite(str(folder / f"{label}_{index}.png"), image)
    return train_dir, val_dir
