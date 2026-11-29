from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src import evaluate, train
from src.model_loader import load_model_bundle


def _make_segmentation_folders(root: Path) -> tuple[Path, Path, Path, Path]:
    folders = [root / name for name in ("images", "masks", "val_images", "val_masks")]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(21)
    for index in range(2):
        image = rng.integers(0, 255, (64, 64), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[18:36, 18:36] = 255
        cv2.imwrite(str(folders[0] / f"case_{index}.png"), image)
        cv2.imwrite(str(folders[1] / f"case_{index}_mask.png"), mask)
        cv2.imwrite(str(folders[2] / f"val_{index}.png"), image)
        cv2.imwrite(str(folders[3] / f"val_{index}_mask.png"), mask)
    return folders[0], folders[1], folders[2], folders[3]


def _make_classification_folders(root: Path) -> tuple[Path, Path]:
    train_dir = root / "train"
    val_dir = root / "val"
    rng = np.random.default_rng(23)
    for base in (train_dir, val_dir):
        for label in ("class_a", "class_b"):
            folder = base / label
            folder.mkdir(parents=True, exist_ok=True)
            for index in range(2):
                image = rng.integers(0, 255, (64, 64), dtype=np.uint8)
                cv2.imwrite(str(folder / f"{label}_{index}.png"), image)
    return train_dir, val_dir


def test_segmentation_training_and_evaluation(tmp_path: Path) -> None:
    image_dir, mask_dir, val_image_dir, val_mask_dir = _make_segmentation_folders(tmp_path / "segdata")
    output = tmp_path / "segmentation.pt"
    assert train.main(
        [
            "--task", "segmentation",
            "--train-images", str(image_dir),
            "--train-masks", str(mask_dir),
            "--val-images", str(val_image_dir),
            "--val-masks", str(val_mask_dir),
            "--output", str(output),
            "--epochs", "1",
            "--batch-size", "2",
            "--image-size", "64",
            "--base-channels", "4",
            "--depth", "2",
            "--seed", "5",
            "--device", "cpu",
        ]
    ) == 0
    assert output.is_file()
    bundle = load_model_bundle(output)
    assert bundle.task == "segmentation"

    report_path = tmp_path / "seg_report.json"
    assert evaluate.main(
        [
            "--model", str(output),
            "--images", str(val_image_dir),
            "--masks", str(val_mask_dir),
            "--batch-size", "2",
            "--output", str(report_path),
        ]
    ) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["samples"] == 2
    assert 0.0 <= report["metrics"]["dice"] <= 1.0
    assert report["clinical_validation"] is False


def test_classification_training_and_evaluation(tmp_path: Path) -> None:
    train_dir, val_dir = _make_classification_folders(tmp_path / "clsdata")
    output = tmp_path / "classification.pt"
    assert train.main(
        [
            "--task", "classification",
            "--train-dir", str(train_dir),
            "--val-dir", str(val_dir),
            "--output", str(output),
            "--epochs", "1",
            "--batch-size", "2",
            "--image-size", "64",
            "--base-channels", "4",
            "--seed", "6",
            "--device", "cpu",
        ]
    ) == 0
    assert output.is_file()
    bundle = load_model_bundle(output)
    assert bundle.class_names == ("class_a", "class_b")

    report_path = tmp_path / "cls_report.json"
    assert evaluate.main(
        [
            "--model", str(output),
            "--data-dir", str(val_dir),
            "--batch-size", "2",
            "--output", str(report_path),
        ]
    ) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["samples"] == 4
    assert 0.0 <= report["metrics"]["accuracy"] <= 1.0
