#!/usr/bin/env python3
"""Run W&B Bayesian sweeps for all gesture detection models.

Usage:
    # Run single model sweep
    CUDA_VISIBLE_DEVICES=0 python run_sweeps.py --model stgcn --count 30

    # Run all 4 model sweeps sequentially
    CUDA_VISIBLE_DEVICES=0 python run_sweeps.py --count 30
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[0] / ".." / "envisionhg-training" / "src"))

import wandb

from src.data.dataset import GestureSkeletonDataset, build_datasets, LABEL_MAP_3CLASS
from src.models.stgcn import make_stgcn
from src.models.ctrgcn import make_ctrgcn
from src.models.mstcn import make_mstcn
from src.models.poseformer import make_poseformer
from src.utils.reproducibility import set_seed

from data import (
    load_structured_dataset,
    get_speaker_video_map,
    create_speaker_folds,
    extract_videos_for_speakers,
)

DATA_PATH = Path(__file__).parent / ".." / "envisionhg-training" / "data" / "landmarks_world_92_structured_v3.npz"
LABELS = ("Gesture", "NoGesture", "Move")
SEED = 42

# ── Sweep configs ─────────────────────────────────────────────────────

SWEEP_CONFIGS = {
    "stgcn": {
        "method": "bayes",
        "metric": {"name": "val_balanced_accuracy", "goal": "maximize"},
        "parameters": {
            "lr": {"min": 0.001, "max": 0.3},
            "weight_decay": {"min": 1e-5, "max": 1e-2},
            "dropout": {"min": 0.0, "max": 0.7},
            "batch_size": {"values": [32, 64, 128]},
            "edge_importance": {"values": [True, False]},
            "oversample_move": {"min": 1.0, "max": 3.0},
        },
    },
    "ctrgcn": {
        "method": "bayes",
        "metric": {"name": "val_balanced_accuracy", "goal": "maximize"},
        "parameters": {
            "lr": {"min": 0.001, "max": 0.3},
            "weight_decay": {"min": 1e-5, "max": 1e-2},
            "dropout": {"min": 0.0, "max": 0.5},
            "batch_size": {"values": [32, 64, 128]},
            "base_channels": {"values": [32, 64, 128]},
            "oversample_move": {"min": 1.0, "max": 3.0},
        },
    },
    "mstcn": {
        "method": "bayes",
        "metric": {"name": "val_balanced_accuracy", "goal": "maximize"},
        "parameters": {
            "lr": {"min": 1e-4, "max": 1e-2},
            "weight_decay": {"min": 1e-5, "max": 1e-2},
            "batch_size": {"values": [32, 64, 128]},
            "num_features": {"values": [32, 64, 128]},
            "num_stages": {"values": [2, 3, 4]},
            "num_layers": {"values": [6, 8, 10]},
            "oversample_move": {"min": 1.0, "max": 3.0},
        },
    },
    "poseformer": {
        "method": "bayes",
        "metric": {"name": "val_balanced_accuracy", "goal": "maximize"},
        "parameters": {
            "lr": {"min": 1e-5, "max": 1e-2},
            "weight_decay": {"min": 1e-5, "max": 1e-2},
            "dropout": {"min": 0.0, "max": 0.5},
            "batch_size": {"values": [32, 64, 128]},
            "dim": {"values": [32, 64, 128]},
            "depth": {"values": [2, 3, 4, 6]},
            "num_heads": {"values": [2, 4, 8]},
            "oversample_move": {"min": 1.0, "max": 3.0},
        },
    },
}


# ── Deterministic DataLoader worker init ──────────────────────────────

def _worker_init_fn(worker_id: int):
    np.random.seed(SEED + worker_id)


# ── Training function (1-fold CV for sweep) ───────────────────────────

def sweep_train(model_name: str, device: torch.device):
    """Single sweep trial: train 1 fold, report val balanced accuracy."""
    set_seed(SEED)

    run = wandb.run
    config = dict(run.config)

    seq_length = 25
    epochs = 80
    patience = 12

    # Load data (deterministic split via seed=42 in create_speaker_folds)
    dataset = load_structured_dataset(str(DATA_PATH))
    speaker_map = get_speaker_video_map(dataset, LABELS, min_length=seq_length)
    folds = create_speaker_folds(speaker_map, n_folds=3, seed=SEED)

    # Use fold 0 for sweep (consistent across trials)
    val_speakers = folds[0]
    train_speakers = [s for i, f in enumerate(folds) for s in f if i != 0]

    batch_size = config.get("batch_size", 64)
    oversample_move = config.get("oversample_move", 1.5)

    train_videos, train_labels = extract_videos_for_speakers(
        dataset, train_speakers, LABELS, min_length=seq_length
    )
    val_videos, val_labels = extract_videos_for_speakers(
        dataset, val_speakers, LABELS, min_length=seq_length
    )

    train_ds = GestureSkeletonDataset(
        train_videos, train_labels, seq_length=seq_length,
        label_map=LABEL_MAP_3CLASS, oversample_move=oversample_move
    )
    val_ds = GestureSkeletonDataset(
        val_videos, val_labels, seq_length=seq_length,
        label_map=LABEL_MAP_3CLASS,
    )

    g = torch.Generator()
    g.manual_seed(SEED)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
        worker_init_fn=_worker_init_fn, generator=g,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
        worker_init_fn=_worker_init_fn,
    )

    # Build model
    if model_name == "stgcn":
        model = make_stgcn(
            num_classes=3,
            dropout=config.get("dropout", 0.5),
            edge_importance=config.get("edge_importance", True),
        )
    elif model_name == "ctrgcn":
        model = make_ctrgcn(
            num_classes=3,
            base_channels=config.get("base_channels", 64),
            dropout=config.get("dropout", 0.0),
        )
    elif model_name == "mstcn":
        model = make_mstcn(
            num_classes=3,
            num_features=config.get("num_features", 64),
            num_stages=config.get("num_stages", 4),
            num_layers=config.get("num_layers", 10),
        )
    elif model_name == "poseformer":
        model = make_poseformer(
            num_classes=3,
            dim=config.get("dim", 64),
            depth=config.get("depth", 4),
            num_heads=config.get("num_heads", 4),
            dropout=config.get("dropout", 0.1),
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    wandb.log({"n_params": n_params})

    # Class weights (inverse frequency)
    class_counts = np.bincount([LABEL_MAP_3CLASS[l] for l in train_labels], minlength=3)
    class_weights = 1.0 / (class_counts + 1)
    class_weights = class_weights / class_weights.sum() * 3
    criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights).to(device))

    lr = config.get("lr", 0.1)
    wd = config.get("weight_decay", 1e-4)

    if model_name in ("mstcn", "poseformer"):
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                                    weight_decay=wd, nesterov=True)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Train
    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        n_correct = 0
        n_total = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += loss.item()
            n_correct += (logits.argmax(1) == y).sum().item()
            n_total += y.size(0)

        scheduler.step()

        # Validate
        model.eval()
        all_preds, all_labels = [], []
        val_loss = 0.0
        with torch.no_grad():
            for X, y in val_loader:
                X, y_dev = X.to(device), y.to(device)
                logits = model(X)
                val_loss += criterion(logits, y_dev).item()
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y.numpy())

        val_acc = balanced_accuracy_score(all_labels, all_preds)

        wandb.log({
            "epoch": epoch,
            "train_loss": train_loss / len(train_loader),
            "train_accuracy": n_correct / n_total,
            "val_loss": val_loss / len(val_loader),
            "val_balanced_accuracy": val_acc,
            "lr": scheduler.get_last_lr()[0],
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    wandb.log({"best_val_balanced_accuracy": best_val_acc, "final_epoch": epoch})
    return best_val_acc


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["stgcn", "ctrgcn", "mstcn", "poseformer"], default=None)
    parser.add_argument("--count", type=int, default=30, help="Trials per model")
    args = parser.parse_args()

    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    models = [args.model] if args.model else ["stgcn", "ctrgcn", "mstcn", "poseformer"]

    for model_name in models:
        print(f"\n{'='*60}")
        print(f"Starting {model_name.upper()} sweep ({args.count} trials)")
        print(f"{'='*60}\n")

        sweep_config = {
            "name": f"{model_name}_sweep",
            "program": __file__,
            **SWEEP_CONFIGS[model_name],
        }

        sweep_id = wandb.sweep(
            sweep_config,
            project="gesture-detection-benchmark",
            entity="hpi-dc",
        )

        def make_train_fn(name):
            def train_fn():
                with wandb.init() as run:
                    run.tags = [name, "sweep", f"seed_{SEED}"]
                    sweep_train(name, device)
            return train_fn

        wandb.agent(sweep_id, function=make_train_fn(model_name), count=args.count)

        print(f"\n{model_name.upper()} sweep complete.")


if __name__ == "__main__":
    main()
