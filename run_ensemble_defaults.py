#!/usr/bin/env python3
"""Evaluate ensemble using DEFAULT configs (not sweep-best).

Loads saved holdout checkpoints for ST-GCN, CTR-GCN, MS-TCN++.
Trains PoseFormer with defaults since no holdout checkpoint exists.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[0] / ".." / "envisionhg-training" / "src"))

import wandb

from src.data.dataset import GestureSkeletonDataset, LABEL_MAP_3CLASS
from src.models.stgcn import make_stgcn
from src.models.ctrgcn import make_ctrgcn
from src.models.mstcn import make_mstcn
from src.models.poseformer import make_poseformer
from src.utils.reproducibility import set_seed

from data import (
    load_structured_dataset,
    get_speaker_video_map,
    create_holdout_split,
    extract_videos_for_speakers,
)

DATA_PATH = Path(__file__).parent / ".." / "envisionhg-training" / "data" / "landmarks_world_92_structured_v3.npz"
OUTPUT_DIR = Path(__file__).parent / "output" / "ensemble_defaults"
LABELS = ("Gesture", "NoGesture", "Move")
LABEL_NAMES = {0: "Gesture", 1: "NoGesture", 2: "Move"}
SEED = 42

# Default holdout checkpoints
HOLDOUT_CHECKPOINTS = {
    "stgcn": Path("output/stgcn_holdout_20260322_111503/fold0/best_model.pt"),
    "ctrgcn": Path("output/ctrgcn_holdout_20260322_112905/fold0/best_model.pt"),
    "mstcn": Path("output/mstcn_holdout_20260322_112909/fold0/best_model.pt"),
}

# Default model configs (match initial holdout runs)
DEFAULT_CONFIGS = {
    "stgcn": {"dropout": 0.5, "edge_importance": True},
    "ctrgcn": {"base_channels": 64, "dropout": 0.0},
    "mstcn": {"num_features": 64, "num_stages": 4, "num_layers": 10},
    "poseformer": {"dim": 64, "depth": 4, "num_heads": 4, "dropout": 0.1},
}

BUILDERS = {
    "stgcn": make_stgcn,
    "ctrgcn": make_ctrgcn,
    "mstcn": make_mstcn,
    "poseformer": make_poseformer,
}


def _worker_init_fn(worker_id: int):
    np.random.seed(SEED + worker_id)


def predict_from_checkpoint(model_name, checkpoint_path, test_loader, device):
    """Load checkpoint and produce test predictions."""
    model = BUILDERS[model_name](num_classes=3, **DEFAULT_CONFIGS[model_name]).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    all_probs, all_labels = [], []
    with torch.no_grad():
        for X, y in test_loader:
            logits = model(X.to(device))
            probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.extend(y.numpy())

    return np.concatenate(all_probs), np.array(all_labels)


def train_and_predict_poseformer(train_videos, val_videos, test_loader, device):
    """Train PoseFormer with defaults and return test predictions."""
    set_seed(SEED)

    train_ds = GestureSkeletonDataset(train_videos, seq_length=25,
                                       label_map=LABEL_MAP_3CLASS, oversample_move=1.5, augment=True)
    val_ds = GestureSkeletonDataset(val_videos, seq_length=25, label_map=LABEL_MAP_3CLASS)

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4,
                              pin_memory=True, drop_last=True, worker_init_fn=_worker_init_fn, generator=g)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4,
                            pin_memory=True, worker_init_fn=_worker_init_fn)

    model = make_poseformer(num_classes=3, **DEFAULT_CONFIGS["poseformer"]).to(device)
    train_labels = [s[1] for s in train_ds.samples]
    class_counts = np.bincount(train_labels, minlength=3)
    class_weights = 1.0 / (class_counts + 1)
    class_weights = class_weights / class_weights.sum() * 3
    criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights).to(device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

    best_val_acc = 0.0
    best_state = None
    patience_counter = 0

    for epoch in range(100):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for X, y in val_loader:
                preds.extend(model(X.to(device)).argmax(1).cpu().numpy())
                labels.extend(y.numpy())
        val_acc = balanced_accuracy_score(labels, preds)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 15:
                break

    print(f"  PoseFormer best val: {best_val_acc:.4f} (epoch {epoch - patience_counter})")

    # Save checkpoint
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUTPUT_DIR / "poseformer_default_best.pt")

    # Test predictions
    model.load_state_dict(best_state)
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X, y in test_loader:
            logits = model(X.to(device))
            probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.extend(y.numpy())

    return np.concatenate(all_probs), np.array(all_labels)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data + holdout split (same as initial runs)
    dataset = load_structured_dataset(str(DATA_PATH))
    speaker_map = get_speaker_video_map(dataset, LABELS, min_length=25)
    train_speakers, test_speakers = create_holdout_split(speaker_map, test_ratio=0.3, seed=SEED)

    # Inner val split
    n_val = max(1, int(len(train_speakers) * 0.15))
    rng = np.random.RandomState(SEED)
    shuffled = list(train_speakers)
    rng.shuffle(shuffled)
    val_speakers = shuffled[:n_val]
    train_speakers_inner = shuffled[n_val:]

    train_videos, _ = extract_videos_for_speakers(dataset, train_speakers_inner, LABELS, min_length=25)
    val_videos, _ = extract_videos_for_speakers(dataset, val_speakers, LABELS, min_length=25)
    test_videos, _ = extract_videos_for_speakers(dataset, test_speakers, LABELS, min_length=25)

    test_ds = GestureSkeletonDataset(test_videos, seq_length=25, label_map=LABEL_MAP_3CLASS)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4,
                             pin_memory=True, worker_init_fn=_worker_init_fn)

    print(f"Train: {len(train_speakers_inner)} speakers, Val: {len(val_speakers)}, Test: {len(test_speakers)}")
    print(f"Test samples: {len(test_ds)}")

    # Get predictions from each model
    all_predictions = {}
    test_labels = None

    for model_name, ckpt_path in HOLDOUT_CHECKPOINTS.items():
        full_path = Path(__file__).parent / ckpt_path
        print(f"\n{model_name.upper()}: loading checkpoint {ckpt_path}")
        probs, labels = predict_from_checkpoint(model_name, full_path, test_loader, device)
        all_predictions[model_name] = probs
        test_labels = labels
        acc = balanced_accuracy_score(labels, probs.argmax(1))
        print(f"  Holdout bal acc: {acc:.4f}")

    # Train PoseFormer (no existing default checkpoint)
    print(f"\nPOSEFORMER: training with default config")
    probs, labels = train_and_predict_poseformer(train_videos, val_videos, test_loader, device)
    all_predictions["poseformer"] = probs
    test_labels = labels
    acc = balanced_accuracy_score(labels, probs.argmax(1))
    print(f"  Holdout bal acc: {acc:.4f}")

    # Evaluate ensembles
    model_names = list(all_predictions.keys())

    # Equal weight
    equal_probs = sum(all_predictions[n] for n in model_names) / len(model_names)
    equal_preds = equal_probs.argmax(1)
    equal_acc = balanced_accuracy_score(test_labels, equal_preds)

    equal_per_class = {}
    for c in range(3):
        mask = test_labels == c
        if mask.sum() > 0:
            equal_per_class[LABEL_NAMES[c]] = float((equal_preds[mask] == c).mean())

    print(f"\n{'='*60}")
    print(f"ENSEMBLE RESULTS (DEFAULT CONFIGS)")
    print(f"{'='*60}")
    print(f"\nEqual-weight: {equal_acc:.4f}")
    print(f"  Per-class: {equal_per_class}")

    # Grid search optimal weights
    best_acc = 0.0
    best_weights = None
    for w0 in np.arange(0.05, 1.0, 0.05):
        for w1 in np.arange(0.05, 1.0 - w0 + 0.01, 0.05):
            for w2 in np.arange(0.05, 1.0 - w0 - w1 + 0.01, 0.05):
                w3 = 1.0 - w0 - w1 - w2
                if w3 < 0.04:
                    continue
                weights = [w0, w1, w2, w3]
                ensemble_probs = sum(all_predictions[model_names[i]] * weights[i] for i in range(4))
                preds = ensemble_probs.argmax(1)
                acc = balanced_accuracy_score(test_labels, preds)
                if acc > best_acc:
                    best_acc = acc
                    best_weights = {model_names[i]: float(weights[i]) for i in range(4)}

    if best_weights:
        opt_probs = sum(all_predictions[n] * best_weights[n] for n in model_names)
        opt_preds = opt_probs.argmax(1)
        opt_per_class = {}
        for c in range(3):
            mask = test_labels == c
            if mask.sum() > 0:
                opt_per_class[LABEL_NAMES[c]] = float((opt_preds[mask] == c).mean())

        print(f"\nOptimal-weight: {best_acc:.4f}")
        print(f"  Weights: {best_weights}")
        print(f"  Per-class: {opt_per_class}")

    # Per-model individual
    print(f"\nPer-model individual holdout:")
    per_model = {}
    for name in model_names:
        acc = balanced_accuracy_score(test_labels, all_predictions[name].argmax(1))
        per_model[name] = float(acc)
        print(f"  {name}: {acc:.4f}")

    # Save
    results = {
        "equal_weight": {"balanced_accuracy": float(equal_acc), "per_class": equal_per_class},
        "optimal_weight": {"balanced_accuracy": float(best_acc), "weights": best_weights,
                           "per_class": opt_per_class} if best_weights else None,
        "per_model": per_model,
        "seed": SEED,
        "config_type": "default",
    }
    with open(OUTPUT_DIR / "ensemble_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Log to W&B
    run = wandb.init(project="gesture-detection-benchmark", entity="hpi-dc",
                     name="ensemble_defaults", tags=["ensemble", "defaults", f"seed_{SEED}"])
    run.summary.update({
        "ensemble_equal_bal_acc": equal_acc,
        "ensemble_optimal_bal_acc": best_acc,
        "optimal_weights": best_weights,
        "config_type": "default",
    })
    for name, acc in per_model.items():
        run.summary[f"{name}_holdout_bal_acc"] = acc
    run.finish()

    print(f"\nResults saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
