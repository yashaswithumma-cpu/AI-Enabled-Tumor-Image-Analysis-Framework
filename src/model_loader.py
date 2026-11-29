from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch import nn

from src.errors import ModelLoadError
from src.models import ClassifierConfig, SmallCNN, UNet, UNetConfig

CHECKPOINT_FORMAT = 1


@dataclass
class ModelBundle:
    model: nn.Module
    task: str
    input_size: int
    threshold: float
    class_names: tuple[str, ...]
    normalization: str
    checkpoint_path: str
    device: torch.device


def _config_from_dict(cls: type, raw: object, label: str) -> object:
    if not isinstance(raw, dict):
        raise ModelLoadError(f"{label} must be a dictionary")
    allowed = {field.name for field in fields(cls)}
    unknown = set(raw) - allowed
    if unknown:
        raise ModelLoadError(f"Unknown {label} keys: {sorted(unknown)}")
    try:
        return cls(**raw)
    except (TypeError, ValueError) as exc:
        raise ModelLoadError(f"Invalid {label}: {exc}") from exc


def resolve_device(requested: str = "cpu") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ModelLoadError("CUDA was requested but is not available")
    if requested not in {"cpu", "cuda", "auto"}:
        raise ModelLoadError("device must be 'cpu', 'cuda' or 'auto'")
    return torch.device(requested)


def load_model_bundle(path: str | Path, device: str = "cpu") -> ModelBundle:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise ModelLoadError(f"Checkpoint not found: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ModelLoadError(
            f"Could not load checkpoint '{checkpoint_path.name}'. "
            "Only trusted checkpoints produced by this project can be loaded."
        ) from exc

    if not isinstance(checkpoint, dict):
        raise ModelLoadError("Checkpoint must contain a dictionary")
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT:
        raise ModelLoadError("Unsupported or missing checkpoint format_version")
    task = checkpoint.get("task")
    if task not in {"segmentation", "classification"}:
        raise ModelLoadError("Checkpoint task must be 'segmentation' or 'classification'")

    model_config_raw = checkpoint.get("model_config")
    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ModelLoadError("Checkpoint does not contain a state_dict")

    class_names_raw = checkpoint.get("class_names", [])
    if not isinstance(class_names_raw, (list, tuple)) or not all(
        isinstance(name, str) for name in class_names_raw
    ):
        raise ModelLoadError("class_names must be a list of strings")
    class_names = tuple(class_names_raw)
    if task == "classification" and len(class_names) < 2:
        raise ModelLoadError("Classification checkpoints require at least two class names")

    input_size = checkpoint.get("input_size")
    if not isinstance(input_size, int) or not 64 <= input_size <= 1024:
        raise ModelLoadError("Checkpoint input_size is invalid")
    normalization = checkpoint.get("normalization", "minmax")
    if normalization not in {"minmax", "zscore"}:
        raise ModelLoadError("Checkpoint normalization is invalid")
    threshold = checkpoint.get("threshold", 0.5)
    if not isinstance(threshold, (float, int)) or not 0.0 <= float(threshold) <= 1.0:
        raise ModelLoadError("Checkpoint threshold is invalid")

    if task == "segmentation":
        config = _config_from_dict(UNetConfig, model_config_raw, "model_config")
        if config.out_channels != 1:
            raise ModelLoadError("Only single-channel binary segmentation is supported")
        model: nn.Module = UNet(config)
        expected_classes: tuple[str, ...] = ()
    else:
        config = _config_from_dict(ClassifierConfig, model_config_raw, "model_config")
        if config.num_classes != len(class_names):
            raise ModelLoadError("num_classes does not match class_names")
        model = SmallCNN(config)
        expected_classes = class_names

    cleaned_state = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }
    try:
        model.load_state_dict(cleaned_state, strict=True)
    except (RuntimeError, ValueError) as exc:
        raise ModelLoadError(f"Checkpoint state_dict is incompatible: {exc}") from exc

    target_device = resolve_device(device)
    model.to(target_device)
    model.eval()
    return ModelBundle(
        model=model,
        task=task,
        input_size=input_size,
        threshold=float(threshold),
        class_names=expected_classes,
        normalization=normalization,
        checkpoint_path=str(checkpoint_path),
        device=target_device,
    )
