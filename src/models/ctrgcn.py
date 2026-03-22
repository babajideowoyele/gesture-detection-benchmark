"""Channel-wise Topology Refinement Graph Convolution (CTR-GCN).

Reference: Chen et al. "Channel-wise Topology Refinement Graph Convolution
           for Skeleton-Based Action Recognition" (ICCV 2021)

Key innovation: learns channel-specific graph topologies instead of
sharing one adjacency matrix across all channels.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .skeleton_graph import get_normalized_adjacency, NUM_JOINTS, NUM_COORDS


class CTRGraphConv(nn.Module):
    """Channel-wise Topology Refinement Graph Convolution."""

    def __init__(self, in_channels: int, out_channels: int, num_joints: int = NUM_JOINTS):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_joints = num_joints

        # Shared topology (static adjacency)
        A = get_normalized_adjacency(self_loops=True)
        self.register_buffer('A', torch.FloatTensor(A))

        # Channel-specific topology refinement
        # Learn residual adjacency per channel group
        self.num_subsets = 3
        self.conv = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            for _ in range(self.num_subsets)
        ])

        # Topology refinement: learn channel-specific adjustments
        # Maps: (N, C_in, T, V) → (N, V, V) per subset
        self.alpha = nn.Parameter(torch.zeros(self.num_subsets))

        # Channel attention for topology
        self.fc_a = nn.Linear(in_channels, num_joints)
        self.fc_b = nn.Linear(in_channels, num_joints)

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, T, V)
        Returns:
            (N, C_out, T, V)
        """
        N, C, T, V = x.size()

        # Compute dynamic adjacency refinement
        # Pool over time: (N, C, V) → (N, V, V)
        x_pooled = x.mean(dim=2)  # (N, C, V)
        x_t = x_pooled.permute(0, 2, 1)  # (N, V, C)

        a = self.fc_a(x_t)  # (N, V, V)
        b = self.fc_b(x_t)  # (N, V, V)
        A_dynamic = F.softmax(torch.bmm(a, b.transpose(1, 2)) / (V ** 0.5), dim=-1)

        out = 0
        for k in range(self.num_subsets):
            # Combine static + dynamic topology
            A_k = self.A.unsqueeze(0) + self.alpha[k] * A_dynamic  # (N, V, V)

            # Spatial aggregation
            x_a = torch.einsum('nctv,nvw->nctw', x, A_k)
            out = out + self.conv[k](x_a)

        return self.relu(self.bn(out))


class CTRGCNBlock(nn.Module):
    """One CTR-GCN block: spatial CTR-GCN + temporal conv + residual."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        temporal_kernel: int = 9,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.gcn = CTRGraphConv(in_channels, out_channels)

        # Multi-scale temporal convolution
        padding = (temporal_kernel - 1) // 2
        self.tcn = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, (temporal_kernel, 1),
                      stride=(stride, 1), padding=(padding, 0)),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(dropout)

        # Residual
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        x = self.gcn(x)
        x = self.tcn(x)
        x = self.dropout(x)
        return self.relu(x + res)


class CTRGCN(nn.Module):
    """CTR-GCN model for gesture detection.

    Input: (N, C=4, T=25, V=23)
    Output: (N, num_classes)
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = NUM_COORDS,
        num_joints: int = NUM_JOINTS,
        base_channels: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()

        # Data normalization
        self.data_bn = nn.BatchNorm1d(in_channels * num_joints)

        # CTR-GCN blocks
        self.layers = nn.ModuleList([
            CTRGCNBlock(in_channels, base_channels, stride=1, dropout=dropout),
            CTRGCNBlock(base_channels, base_channels, stride=1, dropout=dropout),
            CTRGCNBlock(base_channels, base_channels, stride=1, dropout=dropout),
            CTRGCNBlock(base_channels, base_channels * 2, stride=2, dropout=dropout),
            CTRGCNBlock(base_channels * 2, base_channels * 2, stride=1, dropout=dropout),
            CTRGCNBlock(base_channels * 2, base_channels * 2, stride=1, dropout=dropout),
            CTRGCNBlock(base_channels * 2, base_channels * 4, stride=2, dropout=dropout),
            CTRGCNBlock(base_channels * 4, base_channels * 4, stride=1, dropout=dropout),
            CTRGCNBlock(base_channels * 4, base_channels * 4, stride=1, dropout=dropout),
        ])

        self.fc = nn.Linear(base_channels * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, T, V = x.size()

        # Data normalization
        x = x.permute(0, 1, 3, 2).contiguous().view(N, C * V, T)
        x = self.data_bn(x)
        x = x.view(N, C, V, T).permute(0, 1, 3, 2).contiguous()

        for layer in self.layers:
            x = layer(x)

        x = F.adaptive_avg_pool2d(x, 1).squeeze(-1).squeeze(-1)
        return self.fc(x)


def make_ctrgcn(
    num_classes: int = 3,
    base_channels: int = 64,
    dropout: float = 0.0,
) -> CTRGCN:
    return CTRGCN(num_classes=num_classes, base_channels=base_channels, dropout=dropout)
