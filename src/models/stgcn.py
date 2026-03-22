"""Spatial-Temporal Graph Convolutional Network (ST-GCN) for gesture detection.

Reference: Yan et al. "Spatial Temporal Graph Convolutional Networks
           for Skeleton-Based Action Recognition" (AAAI 2018)

Adapted for 23-joint upper-body skeleton from MediaPipe.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .skeleton_graph import get_normalized_adjacency, NUM_JOINTS, NUM_COORDS


class GraphConv(nn.Module):
    """Spatial graph convolution layer."""

    def __init__(self, in_channels: int, out_channels: int, A: torch.Tensor):
        super().__init__()
        self.num_subsets = A.size(0)  # number of adjacency partitions
        self.conv = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            for _ in range(self.num_subsets)
        ])
        self.A = A  # registered as buffer in parent

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, T, V) - batch, channels, time, vertices
            A: (K, V, V) - K adjacency subsets
        Returns:
            (N, C_out, T, V)
        """
        out = 0
        for k in range(self.num_subsets):
            # x @ A[k] for spatial aggregation
            # x: (N, C, T, V), A[k]: (V, V) → result: (N, C, T, V)
            x_a = torch.einsum('nctv,vw->nctw', x, A[k])
            out = out + self.conv[k](x_a)
        return out


class STGCNBlock(nn.Module):
    """One ST-GCN block: spatial GCN + temporal Conv + residual."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: torch.Tensor,
        stride: int = 1,
        temporal_kernel: int = 9,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.gcn = GraphConv(in_channels, out_channels, A)
        self.bn_s = nn.BatchNorm2d(out_channels)

        # Temporal convolution
        padding = (temporal_kernel - 1) // 2
        self.tcn = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, (temporal_kernel, 1),
                      stride=(stride, 1), padding=(padding, 0)),
            nn.BatchNorm2d(out_channels),
        )
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

        # Residual connection
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        x = self.relu(self.bn_s(self.gcn(x, A)))
        x = self.tcn(x)
        x = self.dropout(x)
        return self.relu(x + res)


class STGCN(nn.Module):
    """ST-GCN model for gesture detection.

    Input: (N, C=4, T=25, V=23) - batch of skeleton sequences
    Output: (N, num_classes) - class logits
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = NUM_COORDS,
        num_joints: int = NUM_JOINTS,
        layer_configs: list = None,
        dropout: float = 0.5,
        edge_importance: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes

        # Default layer configs: [out_channels, temporal_kernel, stride]
        if layer_configs is None:
            layer_configs = [
                (64, 9, 1),
                (64, 9, 1),
                (64, 9, 1),
                (128, 9, 2),
                (128, 9, 1),
                (128, 9, 1),
                (256, 9, 2),
                (256, 9, 1),
                (256, 9, 1),
            ]

        # Build adjacency matrix (3 partitions: identity, inward, outward)
        A = self._build_partitioned_adjacency()
        self.register_buffer('A', A)
        self.num_subsets = A.size(0)

        # Optional learnable edge importance
        if edge_importance:
            self.edge_importance = nn.ParameterList([
                nn.Parameter(torch.ones_like(A))
                for _ in range(len(layer_configs))
            ])
        else:
            self.edge_importance = [1.0] * len(layer_configs)

        # Data batch normalization
        self.data_bn = nn.BatchNorm1d(in_channels * num_joints)

        # Build ST-GCN layers
        self.layers = nn.ModuleList()
        c_in = in_channels
        for out_c, t_kernel, stride in layer_configs:
            self.layers.append(
                STGCNBlock(c_in, out_c, A, stride, t_kernel, dropout)
            )
            c_in = out_c

        # Classification head
        self.fc = nn.Linear(c_in, num_classes)

    def _build_partitioned_adjacency(self) -> torch.Tensor:
        """Build 3-partition adjacency: {identity, centripetal, centrifugal}.

        Partition strategy from ST-GCN paper (spatial configuration partitioning).
        """
        A_norm = get_normalized_adjacency(self_loops=True)

        # For simplicity, use uniform partitioning (single normalized A)
        # More complex strategies (distance, spatial) can be added later
        A = torch.FloatTensor(A_norm).unsqueeze(0)  # (1, V, V)

        # Add identity as second partition
        I = torch.eye(NUM_JOINTS).unsqueeze(0)  # (1, V, V)

        return torch.cat([A, I], dim=0)  # (2, V, V)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, T, V) where C=4(coords), T=25(frames), V=23(joints)
        Returns:
            (N, num_classes) logits
        """
        N, C, T, V = x.size()

        # Data normalization
        x = x.permute(0, 1, 3, 2).contiguous().view(N, C * V, T)
        x = self.data_bn(x)
        x = x.view(N, C, V, T).permute(0, 1, 3, 2).contiguous()  # (N, C, T, V)

        # ST-GCN blocks
        for layer, importance in zip(self.layers, self.edge_importance):
            x = layer(x, self.A * importance)

        # Global average pooling over time and joints
        x = F.adaptive_avg_pool2d(x, 1).squeeze(-1).squeeze(-1)  # (N, C_out)

        # Classification
        return self.fc(x)


def make_stgcn(
    num_classes: int = 3,
    dropout: float = 0.5,
    edge_importance: bool = True,
    layer_configs: list = None,
) -> STGCN:
    """Factory function to create an ST-GCN model."""
    return STGCN(
        num_classes=num_classes,
        dropout=dropout,
        edge_importance=edge_importance,
        layer_configs=layer_configs,
    )
