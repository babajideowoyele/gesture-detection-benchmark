"""
Skeleton graph definitions for GCN-based gesture detection.

Defines the adjacency matrix for the 23 upper-body MediaPipe landmarks
used in the EnvisionHG dataset.
"""

import numpy as np


# 23 upper-body landmarks from MediaPipe Holistic (world coordinates)
JOINT_NAMES = [
    'NOSE',                # 0
    'LEFT_EYE_INNER',      # 1
    'LEFT_EYE',            # 2
    'LEFT_EYE_OUTER',      # 3
    'RIGHT_EYE_INNER',     # 4
    'RIGHT_EYE',           # 5
    'RIGHT_EYE_OUTER',     # 6
    'LEFT_EAR',            # 7
    'RIGHT_EAR',           # 8
    'MOUTH_LEFT',          # 9
    'MOUTH_RIGHT',         # 10
    'LEFT_SHOULDER',       # 11
    'RIGHT_SHOULDER',      # 12
    'LEFT_ELBOW',          # 13
    'RIGHT_ELBOW',         # 14
    'LEFT_WRIST',          # 15
    'RIGHT_WRIST',         # 16
    'LEFT_PINKY',          # 17
    'LEFT_INDEX',          # 18
    'LEFT_THUMB',          # 19
    'RIGHT_PINKY',         # 20
    'RIGHT_INDEX',         # 21
    'RIGHT_THUMB',         # 22
]

NUM_JOINTS = len(JOINT_NAMES)
NUM_COORDS = 4  # x, y, z, visibility

# Natural skeleton edges (undirected)
SKELETON_EDGES = [
    # Face
    (0, 1), (1, 2), (2, 3),       # nose → left eye chain
    (0, 4), (4, 5), (5, 6),       # nose → right eye chain
    (0, 9), (0, 10),              # nose → mouth
    (3, 7), (6, 8),               # outer eyes → ears
    # Upper body
    (7, 11), (8, 12),             # ears → shoulders
    (11, 12),                      # shoulder → shoulder
    # Left arm
    (11, 13), (13, 15),           # shoulder → elbow → wrist
    # Right arm
    (12, 14), (14, 16),           # shoulder → elbow → wrist
    # Left hand
    (15, 17), (15, 18), (15, 19), # wrist → pinky, index, thumb
    # Right hand
    (16, 20), (16, 21), (16, 22), # wrist → pinky, index, thumb
]


def get_adjacency_matrix(self_loops: bool = True) -> np.ndarray:
    """Build adjacency matrix from skeleton edges."""
    A = np.zeros((NUM_JOINTS, NUM_JOINTS), dtype=np.float32)
    for i, j in SKELETON_EDGES:
        A[i, j] = 1.0
        A[j, i] = 1.0
    if self_loops:
        A += np.eye(NUM_JOINTS, dtype=np.float32)
    return A


def get_normalized_adjacency(self_loops: bool = True) -> np.ndarray:
    """Symmetric normalized adjacency: D^{-1/2} A D^{-1/2}."""
    A = get_adjacency_matrix(self_loops=self_loops)
    D = np.diag(A.sum(axis=1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D)))
    return D_inv_sqrt @ A @ D_inv_sqrt


def reshape_flat_to_graph(flat_features: np.ndarray) -> np.ndarray:
    """Reshape flat (batch, seq_len, 92) → (batch, seq_len, 23, 4).

    Input: (batch, 25, 92) where 92 = 23 joints × 4 coords (x, y, z, vis)
    Output: (batch, 25, 23, 4)
    """
    batch_shape = flat_features.shape[:-1]
    return flat_features.reshape(*batch_shape, NUM_JOINTS, NUM_COORDS)


# Joint groups for partition-based GCN strategies (CTR-GCN style)
JOINT_GROUPS = {
    'face': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'torso': [11, 12],
    'left_arm': [13, 15, 17, 18, 19],
    'right_arm': [14, 16, 20, 21, 22],
}

# Body part pairs for spatial attention
SYMMETRIC_PAIRS = [
    (1, 4), (2, 5), (3, 6),     # eyes
    (7, 8),                       # ears
    (9, 10),                      # mouth
    (11, 12),                     # shoulders
    (13, 14),                     # elbows
    (15, 16),                     # wrists
    (17, 20), (18, 21), (19, 22), # fingers
]
