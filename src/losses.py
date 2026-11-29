from __future__ import annotations

import torch
import torch.nn.functional as functional


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    targets = targets.to(probabilities.dtype)
    intersection = (probabilities * targets).sum(dim=(2, 3))
    denominator = probabilities.square().sum(dim=(2, 3)) + targets.square().sum(dim=(2, 3))
    dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
    return 1.0 - dice.mean()


def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = functional.binary_cross_entropy_with_logits(logits, targets.to(logits.dtype))
    return bce + soft_dice_loss(logits, targets)
