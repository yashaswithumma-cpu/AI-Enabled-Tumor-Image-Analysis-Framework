from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.errors import InvalidImageError
from src.preprocessing import normalize_gray, prepare_mask, resize_gray, to_grayscale

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def collect_images(directory: str | Path) -> list[Path]:
    root = Path(directory)
    if not root.is_dir():
        raise InvalidImageError(f"Image directory not found: {root}")
    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise InvalidImageError(f"No supported images found in {root}")
    return paths


def _read_gray(path: Path) -> np.ndarray:
    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if array is None:
        raise InvalidImageError(f"Could not read image: {path}")
    return to_grayscale(array)


class SegmentationPairDataset(Dataset):
    def __init__(
        self,
        image_paths: list[Path],
        mask_paths: list[Path],
        image_size: int,
        normalization: str = "minmax",
        augment: bool = False,
    ) -> None:
        if len(image_paths) != len(mask_paths):
            raise InvalidImageError("The number of images and masks must match")
        self.pairs = list(zip(image_paths, mask_paths))
        self.image_size = int(image_size)
        self.normalization = normalization
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.pairs[index]
        image = resize_gray(_read_gray(image_path), self.image_size)
        mask_array = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask_array is None:
            raise InvalidImageError(f"Could not read mask: {mask_path}")
        mask = prepare_mask(mask_array, self.image_size)
        if self.augment and random.random() < 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()
        tensor = torch.from_numpy(normalize_gray(image, self.normalization)[None, ...]).float()
        target = torch.from_numpy(mask[None, ...].astype(np.float32))
        return tensor, target


class ClassificationFolderDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        image_size: int,
        class_names: list[str] | tuple[str, ...] | None = None,
        normalization: str = "minmax",
        augment: bool = False,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise InvalidImageError(f"Classification directory not found: {self.root}")
        if class_names is None:
            class_names = sorted(
                path.name for path in self.root.iterdir() if path.is_dir()
            )
        self.class_names = tuple(class_names)
        if len(self.class_names) < 2:
            raise InvalidImageError("At least two class folders are required")
        self.samples: list[tuple[Path, int]] = []
        for label, name in enumerate(self.class_names):
            folder = self.root / name
            if not folder.is_dir():
                raise InvalidImageError(f"Class folder not found: {folder}")
            self.samples.extend((path, label) for path in collect_images(folder))
        if not self.samples:
            raise InvalidImageError(f"No images found in {self.root}")
        self.image_size = int(image_size)
        self.normalization = normalization
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        image = resize_gray(_read_gray(path), self.image_size)
        if self.augment and random.random() < 0.5:
            image = np.fliplr(image).copy()
        tensor = torch.from_numpy(normalize_gray(image, self.normalization)[None, ...]).float()
        return tensor, label
