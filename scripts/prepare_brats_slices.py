from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def _find_one(root: Path, pattern: str) -> Path:
    matches = sorted(path for path in root.rglob(pattern) if path.is_file())
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {pattern} file under {root}, found {len(matches)}")
    return matches[0]


def _to_uint8(volume_slice: np.ndarray) -> np.ndarray:
    data = np.nan_to_num(volume_slice.astype(np.float32))
    low = float(np.percentile(data, 1))
    high = float(np.percentile(data, 99))
    if high <= low:
        return np.zeros(data.shape, dtype=np.uint8)
    scaled = (data - low) * (255.0 / (high - low))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert one licensed BraTS-style NIfTI case to 2D PNG slices."
    )
    parser.add_argument("--case-dir", required=True, help="Directory containing *_t1c.nii.gz and *_seg.nii.gz")
    parser.add_argument("--output-root", default="data/segmentation")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--case-id")
    parser.add_argument("--keep-empty", action="store_true")
    parser.add_argument(
        "--confirm-research-use",
        action="store_true",
        help="Required confirmation that you accepted the dataset license and research-use terms",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.confirm_research_use:
        parser.error("you must accept the dataset license with --confirm-research-use")

    case_dir = Path(args.case_dir)
    if not case_dir.is_dir():
        parser.error(f"case directory not found: {case_dir}")
    try:
        import nibabel as nib
    except ImportError as exc:
        parser.error("nibabel is required for NIfTI conversion: pip install nibabel")

    image_path = _find_one(case_dir, "*_t1c.nii.gz")
    mask_path = _find_one(case_dir, "*_seg.nii.gz")
    image_volume = np.asarray(nib.load(str(image_path)).dataobj)
    mask_volume = np.asarray(nib.load(str(mask_path)).dataobj)
    if image_volume.shape != mask_volume.shape:
        parser.error(f"image and mask shapes differ: {image_volume.shape} vs {mask_volume.shape}")
    if image_volume.ndim != 3:
        parser.error("only 3D volumes are supported")

    case_id = args.case_id or case_dir.name
    image_dir = Path(args.output_root) / args.split / "images"
    mask_dir = Path(args.output_root) / args.split / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for index in range(image_volume.shape[2]):
        mask_slice = mask_volume[:, :, index]
        if not args.keep_empty and not np.any(mask_slice > 0):
            continue
        stem = f"{case_id}_slice_{index:04d}"
        cv2.imwrite(str(image_dir / f"{stem}.png"), _to_uint8(image_volume[:, :, index]))
        cv2.imwrite(str(mask_dir / f"{stem}_mask.png"), (mask_slice > 0).astype(np.uint8) * 255)
        written += 1
    print(f"wrote {written} slices to {image_dir.parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
