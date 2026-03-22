"""Late-fusion ensemble of gesture detection models.

Combines predictions from multiple models via soft voting
(averaging predicted probabilities) or majority voting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .stgcn import make_stgcn
from .ctrgcn import make_ctrgcn
from .mstcn import make_mstcn
from .poseformer import make_poseformer


MODEL_BUILDERS = {
    "stgcn": make_stgcn,
    "ctrgcn": make_ctrgcn,
    "mstcn": make_mstcn,
    "poseformer": make_poseformer,
}


class SoftVotingEnsemble(nn.Module):
    """Ensemble that averages softmax probabilities from multiple models.

    Supports optional per-model weights (learned or fixed).
    """

    def __init__(
        self,
        models: Dict[str, nn.Module],
        weights: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.model_names = list(models.keys())
        self.models = nn.ModuleDict(models)

        if weights is None:
            weights = {name: 1.0 / len(models) for name in models}
        total = sum(weights.values())
        self.weights = {k: v / total for k, v in weights.items()}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, T, V) skeleton input
        Returns:
            (N, num_classes) averaged probabilities
        """
        probs = []
        for name, model in self.models.items():
            logits = model(x)
            p = F.softmax(logits, dim=1)
            probs.append(p * self.weights[name])
        return torch.stack(probs).sum(dim=0)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return class predictions."""
        probs = self.forward(x)
        return probs.argmax(dim=1)


def load_model_from_checkpoint(
    model_name: str,
    checkpoint_path: str | Path,
    num_classes: int = 3,
    device: torch.device = torch.device("cpu"),
    **kwargs,
) -> nn.Module:
    """Load a trained model from checkpoint."""
    builder = MODEL_BUILDERS[model_name]
    model = builder(num_classes=num_classes, **kwargs)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def build_ensemble_from_checkpoints(
    checkpoints: Dict[str, str | Path],
    num_classes: int = 3,
    device: torch.device = torch.device("cpu"),
    weights: Optional[Dict[str, float]] = None,
    model_kwargs: Optional[Dict[str, dict]] = None,
) -> SoftVotingEnsemble:
    """Build ensemble from saved model checkpoints.

    Args:
        checkpoints: {model_name: checkpoint_path}
        num_classes: number of gesture classes
        device: torch device
        weights: optional per-model weights
        model_kwargs: optional per-model constructor kwargs

    Example:
        ensemble = build_ensemble_from_checkpoints({
            "stgcn": "output/stgcn_holdout/best_model.pt",
            "ctrgcn": "output/ctrgcn_holdout/best_model.pt",
            "mstcn": "output/mstcn_holdout/best_model.pt",
        })
    """
    model_kwargs = model_kwargs or {}
    models = {}
    for name, path in checkpoints.items():
        kwargs = model_kwargs.get(name, {})
        models[name] = load_model_from_checkpoint(
            name, path, num_classes=num_classes, device=device, **kwargs
        )

    ensemble = SoftVotingEnsemble(models, weights=weights).to(device)
    ensemble.eval()
    return ensemble


def evaluate_ensemble_from_predictions(
    predictions: Dict[str, np.ndarray],
    labels: np.ndarray,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Evaluate ensemble from pre-computed prediction probabilities.

    Faster than loading models — just combine saved predictions.

    Args:
        predictions: {model_name: (N, num_classes) probability arrays}
        labels: (N,) ground truth labels
        weights: optional per-model weights

    Returns:
        dict with balanced_accuracy, per-class accuracy, and per-model contributions
    """
    from sklearn.metrics import balanced_accuracy_score

    model_names = list(predictions.keys())
    if weights is None:
        weights = {name: 1.0 / len(model_names) for name in model_names}
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}

    # Weighted average of probabilities
    ensemble_probs = sum(
        predictions[name] * weights[name] for name in model_names
    )
    ensemble_preds = ensemble_probs.argmax(axis=1)

    bal_acc = balanced_accuracy_score(labels, ensemble_preds)

    # Per-class
    classes = sorted(set(labels))
    per_class = {}
    for c in classes:
        mask = labels == c
        per_class[c] = (ensemble_preds[mask] == c).mean()

    # Per-model individual performance
    per_model = {}
    for name in model_names:
        preds = predictions[name].argmax(axis=1)
        per_model[name] = balanced_accuracy_score(labels, preds)

    return {
        "balanced_accuracy": bal_acc,
        "per_class": per_class,
        "per_model": per_model,
        "weights": weights,
    }
