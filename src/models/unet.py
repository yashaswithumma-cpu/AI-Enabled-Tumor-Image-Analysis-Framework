from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class UNetConfig:
    in_channels: int = 1
    out_channels: int = 1
    base_channels: int = 16
    depth: int = 4


class _DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, config: UNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or UNetConfig()
        if not 2 <= self.config.depth <= 5:
            raise ValueError("UNet depth must be between 2 and 5")
        if self.config.base_channels < 4:
            raise ValueError("UNet base_channels must be at least 4")

        channels = [self.config.base_channels * (2**i) for i in range(self.config.depth)]
        bottleneck_channels = self.config.base_channels * (2**self.config.depth)

        self.encoders = nn.ModuleList()
        previous = self.config.in_channels
        for width in channels:
            self.encoders.append(_DoubleConv(previous, width))
            previous = width
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _DoubleConv(previous, bottleneck_channels)

        self.up_transposes = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.decoder_indices = list(reversed(range(self.config.depth)))
        for index in self.decoder_indices:
            in_channels = bottleneck_channels if index == self.decoder_indices[0] else channels[index + 1]
            self.up_transposes.append(
                nn.ConvTranspose2d(in_channels, channels[index], 2, stride=2)
            )
            self.decoders.append(_DoubleConv(channels[index] * 2, channels[index]))
        self.output = nn.Conv2d(self.config.base_channels, self.config.out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        current = x
        for encoder in self.encoders:
            current = encoder(current)
            skips.append(current)
            current = self.pool(current)
        current = self.bottleneck(current)
        for level, index in enumerate(self.decoder_indices):
            current = self.up_transposes[level](current)
            if current.shape[-2:] != skips[index].shape[-2:]:
                raise ValueError(
                    "Input spatial dimensions must be divisible by the U-Net downsampling factor"
                )
            current = torch.cat([current, skips[index]], dim=1)
            current = self.decoders[level](current)
        return self.output(current)
