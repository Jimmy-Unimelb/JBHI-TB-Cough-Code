"""Model definitions for the cough denoising pipeline."""

from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


class _SafeBatchNorm1d(nn.BatchNorm1d):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        values_per_channel = input.numel() // input.shape[1] if input.ndim >= 2 else 0
        if self.training and values_per_channel == 1:
            return F.batch_norm(
                input,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                False,
                self.momentum,
                self.eps,
            )
        return super().forward(input)


class FNNBaseline(nn.Module):
    def __init__(
        self,
        input_dim: int = 1032,
        hidden_dim: int = 1024,
        output_dim: int = 129,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.network = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            _SafeBatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            _SafeBatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise ValueError("FNNBaseline input must be a torch.Tensor with shape [B, 1032]")
        if x.ndim != 2:
            raise ValueError(
                f"FNNBaseline input must be 2D with shape [B, {self.input_dim}], "
                f"got {tuple(x.shape)}"
            )
        if x.shape[1] != self.input_dim:
            raise ValueError(
                f"FNNBaseline input feature size must be {self.input_dim}, got {x.shape[1]}"
            )
        return self.network(x)


class SmallUNetMask(nn.Module):
    def __init__(self, channels: Sequence[int] = (16, 32, 64, 128)) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError(f"SmallUNetMask requires four channel sizes, got {tuple(channels)}")
        c1, c2, c3, c4 = [int(channel) for channel in channels]

        self.expected_shape = (1, 129, 128)
        self.encoder1 = _conv_block(1, c1)
        self.encoder2 = _conv_block(c1, c2)
        self.encoder3 = _conv_block(c2, c3)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _conv_block(c3, c4)
        self.decoder3 = _conv_block(c4 + c3, c3)
        self.decoder2 = _conv_block(c3 + c2, c2)
        self.decoder1 = _conv_block(c2 + c1, c1)
        self.output = nn.Sequential(
            nn.Conv2d(c1, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input(x)

        skip1 = self.encoder1(x)
        pooled1 = self.pool(skip1)
        skip2 = self.encoder2(pooled1)
        pooled2 = self.pool(skip2)
        skip3 = self.encoder3(pooled2)
        pooled3 = self.pool(skip3)

        x = self.bottleneck(pooled3)
        x = F.interpolate(x, size=skip3.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decoder3(torch.cat([x, skip3], dim=1))
        x = F.interpolate(x, size=skip2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decoder2(torch.cat([x, skip2], dim=1))
        x = F.interpolate(x, size=skip1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decoder1(torch.cat([x, skip1], dim=1))
        return self.output(x)

    def _validate_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise ValueError(
                "SmallUNetMask input must be a torch.Tensor with shape [B, 1, 129, 128]"
            )
        if x.ndim != 4:
            raise ValueError(
                f"SmallUNetMask input must have shape [B, 1, 129, 128], got {tuple(x.shape)}"
            )
        expected = self.expected_shape
        observed = tuple(x.shape[1:])
        if observed != expected:
            raise ValueError(
                f"SmallUNetMask input must have shape [B, 1, 129, 128], got {tuple(x.shape)}"
            )


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )
