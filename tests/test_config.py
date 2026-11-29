from __future__ import annotations

import json

import pytest

from src.config import load_config


def test_default_config_loads() -> None:
    config = load_config()
    assert config.preprocessing.image_size == 256
    assert config.preprocessing.normalization == "minmax"
    assert 0.0 <= config.segmentation_threshold <= 1.0


def test_custom_config_is_read(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "preprocessing": {"image_size": 128, "normalization": "zscore"},
                "segmentation_threshold": 0.7,
            }
        ),
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.preprocessing.image_size == 128
    assert config.preprocessing.normalization == "zscore"
    assert config.segmentation_threshold == 0.7


def test_invalid_config_is_rejected(tmp_path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"preprocessing": {"normalization": "unknown"}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)
