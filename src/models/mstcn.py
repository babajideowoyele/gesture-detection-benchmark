"""Multi-Stage Temporal Convolutional Network (MS-TCN++).

Reference: Li et al. "MS-TCN++: Multi-Stage Temporal Convolutional Network
           for Action Segmentation" (TPAMI 2020)

Key difference from windowed models: operates on full sequences and outputs
frame-level predictions without a fixed window size.

For this benchmark, we adapt it to work on fixed-length windows (25 frames)
for fair comparison with GCN/CNN baselines. Full-sequence mode is also supported.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .skeleton_graph import NUM_JOINTS, NUM_COORDS


class DilatedResidualLayer(nn.Module):
    """Single dilated temporal convolution with residual connection."""

    def __init__(self, dilation: int, in_channels: int, out_channels: int):
        super().__init__()
        padding = dilation
        self.conv_dilated = nn.Conv1d(
            in_channels, out_channels, kernel_size=3,
            padding=padding, dilation=dilation
        )
        self.conv_1x1 = nn.Conv1d(out_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn(self.conv_dilated(x)))
        out = self.conv_1x1(out)
        out = self.dropout(out)
        return x + out


class SingleStageTCN(nn.Module):
    """One stage of MS-TCN: stack of dilated residual layers."""

    def __init__(
        self,
        in_channels: int,
        num_features: int,
        num_classes: int,
        num_layers: int = 10,
    ):
        super().__init__()
        self.conv_in = nn.Conv1d(in_channels, num_features, kernel_size=1)
        self.layers = nn.ModuleList([
            DilatedResidualLayer(2 ** i, num_features, num_features)
            for i in range(num_layers)
        ])
        self.conv_out = nn.Conv1d(num_features, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C_in, T)
        Returns:
            (N, num_classes, T) - per-frame predictions
        """
        out = self.conv_in(x)
        for layer in self.layers:
            out = layer(out)
        return self.conv_out(out)


class MSTCN(nn.Module):
    """Multi-Stage TCN for gesture detection.

    In windowed mode (default): classifies fixed-length skeleton windows.
    Input: (N, C=4, T=25, V=23) — same as GCN models
    Output: (N, num_classes) — class logits

    Internally flattens joints into channels: (N, 4*23=92, T=25)
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = NUM_JOINTS * NUM_COORDS,  # 92
        num_features: int = 64,
        num_stages: int = 4,
        num_layers_per_stage: int = 10,
    ):
        super().__init__()
        self.num_classes = num_classes

        # First stage takes raw features
        self.stages = nn.ModuleList([
            SingleStageTCN(in_channels, num_features, num_classes, num_layers_per_stage)
        ])

        # Subsequent stages refine predictions
        for _ in range(num_stages - 1):
            self.stages.append(
                SingleStageTCN(num_classes, num_features, num_classes, num_layers_per_stage)
            )

        # Data normalization
        self.data_bn = nn.BatchNorm1d(in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C=4, T=25, V=23) skeleton sequence
        Returns:
            (N, num_classes) logits (pooled over time)
        """
        N, C, T, V = x.size()

        # Flatten joints into channels: (N, C*V, T) = (N, 92, 25)
        x = x.permute(0, 1, 3, 2).contiguous().view(N, C * V, T)
        x = self.data_bn(x)

        # Multi-stage refinement
        outputs = []
        out = self.stages[0](x)  # (N, num_classes, T)
        outputs.append(out)

        for stage in self.stages[1:]:
            out = stage(F.softmax(out, dim=1))  # feed soft predictions
            outputs.append(out)

        # Final stage output, pool over time for classification
        final = outputs[-1]  # (N, num_classes, T)
        logits = final.mean(dim=-1)  # (N, num_classes)

        return logits

    def forward_multistage_loss(self, x: torch.Tensor):
        """Return all stage outputs for multi-stage training loss."""
        N, C, T, V = x.size()
        x = x.permute(0, 1, 3, 2).contiguous().view(N, C * V, T)
        x = self.data_bn(x)

        outputs = []
        out = self.stages[0](x)
        outputs.append(out.mean(dim=-1))

        for stage in self.stages[1:]:
            out = stage(F.softmax(out, dim=1))
            outputs.append(out.mean(dim=-1))

        return outputs


def make_mstcn(
    num_classes: int = 3,
    num_features: int = 64,
    num_stages: int = 4,
    num_layers: int = 10,
) -> MSTCN:
    return MSTCN(
        num_classes=num_classes,
        num_features=num_features,
        num_stages=num_stages,
        num_layers_per_stage=num_layers,
    )
