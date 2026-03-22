"""PoseFormer — Temporal Transformer on pose sequences.

Reference: Zheng et al. "3D Human Pose Estimation with Spatial and Temporal
           Transformers" (ICCV 2021)

Adapted for gesture detection: spatial attention across joints +
temporal attention across frames, then classification head.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .skeleton_graph import NUM_JOINTS, NUM_COORDS


class SpatialAttention(nn.Module):
    """Multi-head self-attention across joints at each timestep."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N*T, V, D)"""
        res = x
        x = self.norm(x)
        x, _ = self.attn(x, x, x)
        x = res + x

        res = x
        x = self.norm2(x)
        x = self.ff(x)
        return res + x


class TemporalAttention(nn.Module):
    """Multi-head self-attention across timesteps for each joint."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N*V, T, D)"""
        res = x
        x = self.norm(x)
        x, _ = self.attn(x, x, x)
        x = res + x

        res = x
        x = self.norm2(x)
        x = self.ff(x)
        return res + x


class PoseFormerBlock(nn.Module):
    """One PoseFormer block: spatial attention → temporal attention."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.spatial = SpatialAttention(dim, num_heads, dropout)
        self.temporal = TemporalAttention(dim, num_heads, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, T, V, D)"""
        N, T, V, D = x.size()

        # Spatial: attend across joints
        x = x.reshape(N * T, V, D)
        x = self.spatial(x)
        x = x.reshape(N, T, V, D)

        # Temporal: attend across frames
        x = x.permute(0, 2, 1, 3).reshape(N * V, T, D)
        x = self.temporal(x)
        x = x.reshape(N, V, T, D).permute(0, 2, 1, 3)

        return x


class PoseFormer(nn.Module):
    """PoseFormer for gesture detection.

    Input: (N, C=4, T=25, V=23)
    Output: (N, num_classes)
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = NUM_COORDS,
        num_joints: int = NUM_JOINTS,
        dim: int = 64,
        depth: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
        seq_length: int = 25,
    ):
        super().__init__()
        self.dim = dim
        self.seq_length = seq_length
        self.num_joints = num_joints

        # Joint embedding
        self.joint_embed = nn.Linear(in_channels, dim)

        # Learnable positional encodings
        self.spatial_pos = nn.Parameter(torch.randn(1, 1, num_joints, dim) * 0.02)
        self.temporal_pos = nn.Parameter(torch.randn(1, seq_length, 1, dim) * 0.02)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            PoseFormerBlock(dim, num_heads, dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, T, V = x.size()

        # (N, C, T, V) → (N, T, V, C) → embed → (N, T, V, D)
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.joint_embed(x)

        # Add positional encodings
        x = x + self.spatial_pos[:, :, :V, :] + self.temporal_pos[:, :T, :, :]

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Pool: mean over time and joints
        x = self.norm(x)
        x = x.mean(dim=(1, 2))  # (N, D)

        return self.fc(x)


def make_poseformer(
    num_classes: int = 3,
    dim: int = 64,
    depth: int = 4,
    num_heads: int = 4,
    dropout: float = 0.1,
) -> PoseFormer:
    return PoseFormer(
        num_classes=num_classes, dim=dim, depth=depth,
        num_heads=num_heads, dropout=dropout,
    )
