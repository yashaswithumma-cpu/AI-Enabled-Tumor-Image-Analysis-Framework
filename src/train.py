from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import ClassificationFolderDataset, SegmentationPairDataset, collect_images
from src.evaluation import evaluate_classification, evaluate_segmentation
from src.losses import bce_dice_loss
from src.model_loader import resolve_device
from src.models import ClassifierConfig, SmallCNN, UNet, UNetConfig

CHECKPOINT_FORMAT = 1


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _normalized_stem(path: Path) -> str:
    stem = path.stem.lower()
    for suffix in ("_mask", "-mask", "_label", "-label"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    for prefix in ("mask_", "label_"):
        if stem.startswith(prefix):
            return stem[len(prefix) :]
    return stem


def pair_masks(image_paths: list[Path], mask_paths: list[Path]) -> tuple[list[Path], list[Path]]:
    mask_lookup: dict[str, Path] = {}
    duplicates: set[str] = set()
    for path in mask_paths:
        key = _normalized_stem(path)
        if key in mask_lookup:
            duplicates.add(key)
        mask_lookup[key] = path
    if duplicates:
        raise ValueError(f"Ambiguous mask stems: {sorted(duplicates)}")
    paired: list[tuple[Path, Path]] = []
    missing: list[str] = []
    for path in image_paths:
        key = _normalized_stem(path)
        mask = mask_lookup.get(key)
        if mask is None:
            missing.append(path.name)
        else:
            paired.append((path, mask))
    if missing:
        raise ValueError(
            f"No matching mask found for {len(missing)} images "
            f"(first: {missing[:3]}). Use matching stems or '_mask' suffixes."
        )
    return [pair[0] for pair in paired], [pair[1] for pair in paired]


def load_class_names(path: str | None) -> list[str] | None:
    if path is None:
        return None
    import json

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        names = raw.get("class_names")
    else:
        names = raw
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        raise ValueError("labels file must contain a 'class_names' list of strings")
    if len(set(names)) != len(names):
        raise ValueError("class names must be unique")
    return names


def _train_segmentation(args: argparse.Namespace, device: torch.device) -> Path:
    train_images = collect_images(args.train_images)
    train_masks = collect_images(args.train_masks)
    train_images, train_masks = pair_masks(train_images, train_masks)
    train_dataset = SegmentationPairDataset(
        train_images,
        train_masks,
        args.image_size,
        args.normalization,
        augment=args.augment,
    )

    val_dataset = None
    if args.val_images and args.val_masks:
        val_images = collect_images(args.val_images)
        val_masks = collect_images(args.val_masks)
        val_images, val_masks = pair_masks(val_images, val_masks)
        val_dataset = SegmentationPairDataset(
            val_images, val_masks, args.image_size, args.normalization, augment=False
        )

    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    model_config = UNetConfig(base_channels=args.base_channels, depth=args.depth)
    model = UNet(model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    output = Path(args.output or "models/segmentation_unet.pt")
    validation_metrics = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = bce_dice_loss(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * images.size(0)
        mean_loss = running_loss / len(train_dataset)

        if val_dataset is not None:
            probabilities: list[np.ndarray] = []
            ground_truth: list[np.ndarray] = []
            model.eval()
            with torch.no_grad():
                for images, targets in DataLoader(val_dataset, batch_size=args.batch_size):
                    logits = model(images.to(device))
                    probabilities.append(torch.sigmoid(logits).cpu().numpy())
                    ground_truth.append(targets.numpy())
            validation_metrics = evaluate_segmentation(
                np.concatenate(probabilities, axis=0),
                np.concatenate(ground_truth, axis=0),
                args.threshold,
            ).as_dict()
            print(
                f"epoch {epoch:03d}/{args.epochs} loss={mean_loss:.5f} "
                f"val_dice={validation_metrics['dice']:.5f} "
                f"val_iou={validation_metrics['iou']:.5f}"
            )
        else:
            print(f"epoch {epoch:03d}/{args.epochs} loss={mean_loss:.5f} (no validation set)")

    checkpoint = {
        "format_version": CHECKPOINT_FORMAT,
        "task": "segmentation",
        "state_dict": model.state_dict(),
        "model_config": {
            "in_channels": 1,
            "out_channels": 1,
            "base_channels": args.base_channels,
            "depth": args.depth,
        },
        "input_size": args.image_size,
        "normalization": args.normalization,
        "threshold": args.threshold,
        "class_names": [],
        "training": {
            "epochs": args.epochs,
            "seed": args.seed,
            "train_samples": len(train_dataset),
            "validation_samples": len(val_dataset) if val_dataset is not None else 0,
            "validation_metrics": validation_metrics,
            "clinical_validation": False,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    print(f"saved segmentation checkpoint to {output}")
    return output


def _train_classification(args: argparse.Namespace, device: torch.device) -> Path:
    class_names = load_class_names(args.labels_file)
    train_dataset = ClassificationFolderDataset(
        args.train_dir,
        args.image_size,
        class_names=class_names,
        normalization=args.normalization,
        augment=args.augment,
    )
    class_names = list(train_dataset.class_names)
    val_dataset = None
    if args.val_dir:
        val_dataset = ClassificationFolderDataset(
            args.val_dir,
            args.image_size,
            class_names=class_names,
            normalization=args.normalization,
            augment=False,
        )

    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    model_config = ClassifierConfig(
        num_classes=len(class_names),
        base_channels=args.base_channels,
    )
    model = SmallCNN(model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    output = Path(args.output or "models/classification_cnn.pt")
    validation_metrics = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * images.size(0)
        mean_loss = running_loss / len(train_dataset)

        if val_dataset is not None:
            all_logits: list[np.ndarray] = []
            all_labels: list[np.ndarray] = []
            model.eval()
            with torch.no_grad():
                for images, labels in DataLoader(val_dataset, batch_size=args.batch_size):
                    all_logits.append(model(images.to(device)).cpu().numpy())
                    all_labels.append(labels.numpy())
            predictions = np.concatenate(all_logits, axis=0).argmax(axis=1)
            truth = np.concatenate(all_labels, axis=0)
            validation_metrics = evaluate_classification(truth, predictions, class_names).as_dict()
            print(
                f"epoch {epoch:03d}/{args.epochs} loss={mean_loss:.5f} "
                f"val_accuracy={validation_metrics['accuracy']:.5f} "
                f"val_macro_f1={validation_metrics['macro_f1']:.5f}"
            )
        else:
            print(f"epoch {epoch:03d}/{args.epochs} loss={mean_loss:.5f} (no validation set)")

    checkpoint = {
        "format_version": CHECKPOINT_FORMAT,
        "task": "classification",
        "state_dict": model.state_dict(),
        "model_config": {
            "in_channels": 1,
            "num_classes": len(class_names),
            "base_channels": args.base_channels,
            "dropout": 0.25,
        },
        "input_size": args.image_size,
        "normalization": args.normalization,
        "threshold": 0.5,
        "class_names": class_names,
        "training": {
            "epochs": args.epochs,
            "seed": args.seed,
            "train_samples": len(train_dataset),
            "validation_samples": len(val_dataset) if val_dataset is not None else 0,
            "validation_metrics": validation_metrics,
            "clinical_validation": False,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    print(f"saved classification checkpoint to {output}")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train an educational MRI analysis model from local research data."
    )
    parser.add_argument("--task", choices=("segmentation", "classification"), required=True)
    parser.add_argument("--train-images")
    parser.add_argument("--train-masks")
    parser.add_argument("--val-images")
    parser.add_argument("--val-masks")
    parser.add_argument("--train-dir")
    parser.add_argument("--val-dir")
    parser.add_argument("--labels-file")
    parser.add_argument("--output")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--normalization", choices=("minmax", "zscore"), default="minmax")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--no-augment", action="store_false", dest="augment")
    parser.set_defaults(augment=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.base_channels < 4:
        parser.error("epochs, batch_size must be >= 1 and base_channels must be >= 4")
    if args.task == "segmentation":
        if not args.train_images or not args.train_masks:
            parser.error("segmentation requires --train-images and --train-masks")
        if bool(args.val_images) != bool(args.val_masks):
            parser.error("--val-images and --val-masks must be supplied together")
    else:
        if not args.train_dir:
            parser.error("classification requires --train-dir")

    set_seed(args.seed)
    started = time.perf_counter()
    device = resolve_device(args.device)
    print(f"task={args.task} device={device} seed={args.seed}")
    if args.task == "segmentation":
        _train_segmentation(args, device)
    else:
        _train_classification(args, device)
    print(f"training completed in {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
