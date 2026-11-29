from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PreprocessingConfig:
    image_size: int = 256
    denoise: bool = True
    denoise_h: int = 7
    contrast: bool = True
    clip_limit: float = 2.0
    normalization: str = "minmax"


@dataclass
class AppConfig:
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    segmentation_model: str = "models/segmentation_unet.pt"
    classification_model: str = "models/classification_cnn.pt"
    segmentation_threshold: float = 0.5
    overlay_alpha: float = 0.45
    max_upload_bytes: int = 25 * 1024 * 1024
    min_dimension: int = 32
    max_dimension: int = 8192

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_config(config: AppConfig) -> AppConfig:
    prep = config.preprocessing
    if not 64 <= prep.image_size <= 1024:
        raise ValueError("preprocessing.image_size must be between 64 and 1024")
    if prep.normalization not in {"minmax", "zscore"}:
        raise ValueError("preprocessing.normalization must be 'minmax' or 'zscore'")
    if prep.denoise_h < 1 or prep.clip_limit <= 0:
        raise ValueError("denoise_h must be >= 1 and clip_limit must be > 0")
    if not 0.0 <= config.segmentation_threshold <= 1.0:
        raise ValueError("segmentation_threshold must be between 0 and 1")
    if not 0.0 <= config.overlay_alpha <= 1.0:
        raise ValueError("overlay_alpha must be between 0 and 1")
    if config.min_dimension < 16 or config.max_dimension <= config.min_dimension:
        raise ValueError("invalid image dimension limits")
    if config.max_upload_bytes < 1024:
        raise ValueError("max_upload_bytes is too small")
    return config


def load_config(path: str | Path | None = None) -> AppConfig:
    config_path = Path(path) if path is not None else PROJECT_ROOT / "config" / "default_config.json"
    config = AppConfig()
    if config_path.exists():
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        prep_raw = raw.get("preprocessing", {})
        prep = replace(
            config.preprocessing,
            **{k: v for k, v in prep_raw.items() if hasattr(config.preprocessing, k)},
        )
        config = replace(config, preprocessing=prep)
        for key in (
            "segmentation_model",
            "classification_model",
            "segmentation_threshold",
            "overlay_alpha",
            "max_upload_bytes",
            "min_dimension",
            "max_dimension",
        ):
            if key in raw:
                setattr(config, key, raw[key])
    return _validate_config(config)
