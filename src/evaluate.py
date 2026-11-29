from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.dataset import ClassificationFolderDataset, SegmentationPairDataset, collect_images
from src.errors import InvalidImageError, ModelLoadError
from src.evaluation import evaluate_classification, evaluate_segmentation
from src.model_loader import ModelBundle, load_model_bundle
from src.preprocessing import normalize_gray, resize_gray, to_grayscale
from src.train import pair_masks


class CsvClassificationDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        class_names: tuple[str, ...],
        image_size: int,
        normalization: str,
    ) -> None:
        self.samples: list[tuple[Path, int]] = []
        lookup = {name: index for index, name in enumerate(class_names)}
        with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or not {"path", "label"}.issubset(reader.fieldnames):
                raise ValueError("CSV must contain 'path' and 'label' columns")
            for row in reader:
                label = row["label"].strip()
                if label not in lookup:
                    raise ValueError(f"Unknown class label in CSV: {label}")
                self.samples.append((Path(row["path"].strip()), lookup[label]))
        if not self.samples:
            raise ValueError("CSV contains no samples")
        self.image_size = image_size
        self.normalization = normalization

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if array is None:
            raise ValueError(f"Could not read image: {path}")
        image = resize_gray(to_grayscale(array), self.image_size)
        tensor = torch.from_numpy(
            normalize_gray(image, self.normalization)[None, ...]
        ).float()
        return tensor, label


def _evaluate_segmentation(
    bundle: ModelBundle, args: argparse.Namespace, device: torch.device
) -> dict[str, object]:
    image_paths = collect_images(args.images)
    mask_paths = collect_images(args.masks)
    image_paths, mask_paths = pair_masks(image_paths, mask_paths)
    dataset = SegmentationPairDataset(
        image_paths, mask_paths, bundle.input_size, bundle.normalization, augment=False
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0)
    probabilities: list[np.ndarray] = []
    ground_truth: list[np.ndarray] = []
    bundle.model.eval()
    with torch.no_grad():
        for images, targets in loader:
            logits = bundle.model(images.to(device))
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            ground_truth.append(targets.numpy())
    metrics = evaluate_segmentation(
        np.concatenate(probabilities, axis=0),
        np.concatenate(ground_truth, axis=0),
        args.threshold if args.threshold is not None else bundle.threshold,
    )
    return {
        "task": "segmentation",
        "model": bundle.checkpoint_path,
        "samples": len(dataset),
        "threshold": args.threshold if args.threshold is not None else bundle.threshold,
        "clinical_validation": False,
        "metrics": metrics.as_dict(),
    }


def _evaluate_classification(
    bundle: ModelBundle, args: argparse.Namespace, device: torch.device
) -> dict[str, object]:
    dataset: Dataset
    if args.csv:
        dataset = CsvClassificationDataset(
            args.csv, bundle.class_names, bundle.input_size, bundle.normalization
        )
    elif args.data_dir:
        dataset = ClassificationFolderDataset(
            args.data_dir,
            bundle.input_size,
            class_names=bundle.class_names,
            normalization=bundle.normalization,
            augment=False,
        )
    else:
        raise ValueError("classification evaluation requires --data-dir or --csv")

    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0)
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    bundle.model.eval()
    with torch.no_grad():
        for images, labels in loader:
            logits_list.append(bundle.model(images.to(device)).cpu().numpy())
            labels_list.append(np.asarray(labels))
    predictions = np.concatenate(logits_list, axis=0).argmax(axis=1)
    truth = np.concatenate(labels_list, axis=0)
    metrics = evaluate_classification(truth, predictions, list(bundle.class_names))
    return {
        "task": "classification",
        "model": bundle.checkpoint_path,
        "samples": len(dataset),
        "class_names": list(bundle.class_names),
        "clinical_validation": False,
        "metrics": metrics.as_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained checkpoint on local research data with ground truth."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--images")
    parser.add_argument("--masks")
    parser.add_argument("--data-dir")
    parser.add_argument("--csv")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--output")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        bundle = load_model_bundle(args.model, args.device)
        device = bundle.device
        if bundle.task == "segmentation":
            if not args.images or not args.masks:
                parser.error("segmentation evaluation requires --images and --masks")
            report = _evaluate_segmentation(bundle, args, device)
        else:
            report = _evaluate_classification(bundle, args, device)
    except (InvalidImageError, ModelLoadError, ValueError, OSError) as exc:
        parser.error(str(exc))

    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
        print(f"saved evaluation report to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
