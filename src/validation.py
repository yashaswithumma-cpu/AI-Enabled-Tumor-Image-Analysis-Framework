from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.config import AppConfig
from src.errors import InvalidImageError
from src.preprocessing import as_uint8, to_grayscale

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
ALLOWED_PIL_FORMATS = {"PNG", "JPEG", "TIFF", "BMP"}


@dataclass(frozen=True)
class ValidatedImage:
    name: str
    rgb8: np.ndarray
    gray8: np.ndarray
    width: int
    height: int
    mode: str
    image_format: str
    file_size: int
    warnings: tuple[str, ...]


def validate_upload(data: bytes, filename: str, config: AppConfig) -> ValidatedImage:
    if not data:
        raise InvalidImageError("The uploaded file is empty.")
    if len(data) > config.max_upload_bytes:
        raise InvalidImageError(
            f"File is too large ({len(data) / 1048576:.1f} MB). "
            f"Maximum allowed is {config.max_upload_bytes / 1048576:.1f} MB."
        )
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if f".{suffix}" not in ALLOWED_EXTENSIONS:
        raise InvalidImageError(
            "Unsupported file type. Use PNG, JPEG, TIFF or BMP 2D MRI slices."
        )

    try:
        with Image.open(io.BytesIO(data)) as probe:
            image_format = probe.format or ""
            mode = probe.mode or ""
            width, height = probe.size
            probe.verify()
        if image_format not in ALLOWED_PIL_FORMATS:
            raise InvalidImageError(f"Unsupported image format: {image_format or 'unknown'}.")
        if width < config.min_dimension or height < config.min_dimension:
            raise InvalidImageError(
                f"Image is too small ({width}x{height}). Minimum is "
                f"{config.min_dimension}x{config.min_dimension}."
            )
        if width > config.max_dimension or height > config.max_dimension:
            raise InvalidImageError(
                f"Image is too large ({width}x{height}). Maximum is "
                f"{config.max_dimension}x{config.max_dimension}."
            )
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            array = np.asarray(image)
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise InvalidImageError(f"The file could not be read as a valid image: {exc}") from exc

    try:
        rgb8 = to_grayscale(array)
        rgb8 = cv2.cvtColor(rgb8, cv2.COLOR_GRAY2RGB)
        gray8 = to_grayscale(array)
    except (ValueError, cv2.error) as exc:
        raise InvalidImageError(f"Unsupported image channels or bit depth: {exc}") from exc

    warnings: list[str] = []
    if float(np.std(gray8)) < 1.0:
        warnings.append("The image appears nearly uniform; analysis may not be meaningful.")
    spread = float(np.percentile(gray8, 99) - np.percentile(gray8, 1))
    if spread < 5.0:
        warnings.append("The image has very low contrast; review acquisition quality.")
    if mode not in {"L", "LA", "RGB", "RGBA", "I", "I;16", "F"}:
        warnings.append(f"Unusual Pillow mode '{mode}' was converted to 8-bit grayscale.")

    return ValidatedImage(
        name=filename,
        rgb8=rgb8.astype(np.uint8),
        gray8=as_uint8(gray8),
        width=int(width),
        height=int(height),
        mode=mode,
        image_format=image_format,
        file_size=len(data),
        warnings=tuple(warnings),
    )
