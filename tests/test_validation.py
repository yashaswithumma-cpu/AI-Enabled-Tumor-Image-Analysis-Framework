from __future__ import annotations

import pytest
from PIL import Image

from src.config import AppConfig
from src.errors import InvalidImageError
from src.validation import validate_upload


def test_valid_png_is_accepted(png_bytes: bytes, config: AppConfig) -> None:
    result = validate_upload(png_bytes, "slice.png", config)
    assert result.gray8.shape == (64, 64)
    assert result.rgb8.shape == (64, 64, 3)
    assert result.image_format == "PNG"
    assert result.file_size == len(png_bytes)


def test_empty_file_is_rejected(config: AppConfig) -> None:
    with pytest.raises(InvalidImageError, match="empty"):
        validate_upload(b"", "empty.png", config)


def test_unsupported_extension_is_rejected(png_bytes: bytes, config: AppConfig) -> None:
    with pytest.raises(InvalidImageError, match="Unsupported file type"):
        validate_upload(png_bytes, "slice.dcm", config)


def test_corrupted_file_is_rejected(config: AppConfig) -> None:
    with pytest.raises(InvalidImageError):
        validate_upload(b"not an image", "corrupt.png", config)


def test_small_image_is_rejected(config: AppConfig) -> None:
    from io import BytesIO

    buffer = BytesIO()
    Image.new("L", (16, 16), 128).save(buffer, format="PNG")
    with pytest.raises(InvalidImageError, match="too small"):
        validate_upload(buffer.getvalue(), "small.png", config)


def test_oversized_file_is_rejected(png_bytes: bytes, config: AppConfig) -> None:
    strict = AppConfig(max_upload_bytes=64)
    with pytest.raises(InvalidImageError, match="too large"):
        validate_upload(png_bytes, "slice.png", strict)


def test_16_bit_image_is_converted_to_uint8(config: AppConfig) -> None:
    from io import BytesIO

    import numpy as np

    source = np.linspace(0, 4000, 64 * 64, dtype=np.uint16).reshape(64, 64)
    buffer = BytesIO()
    Image.fromarray(source).save(buffer, format="PNG")
    result = validate_upload(buffer.getvalue(), "slice16.png", config)
    assert result.gray8.dtype == np.uint8
    assert int(result.gray8.max()) == 255
