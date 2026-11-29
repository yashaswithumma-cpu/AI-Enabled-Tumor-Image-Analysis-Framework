from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ClassifierConfig:
    in_channels: int = 1
    num_classes: int = 2
    base_channels: int = 16
    dropout: float = 0.25


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SmallCNN(nn.Module):
    def __init__(self, config: ClassifierConfig | None = None) -> None:
        super().__init__()
        self.config = config or ClassifierConfig()
        if self.config.num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if not 0.0 <= self.config.dropout < 1.0:
            raise ValueError("dropout must be between 0 and 1")

        width = self.config.base_channels
        self.features = nn.Sequential(
            _ConvBlock(self.config.in_channels, width),
            nn.MaxPool2d(2),
            _ConvBlock(width, width * 2),
            nn.MaxPool2d(2),
            _ConvBlock(width * 2, width * 4),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(self.config.dropout),
            nn.Linear(width * 4, self.config.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))
