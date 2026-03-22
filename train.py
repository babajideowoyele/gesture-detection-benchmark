#!/usr/bin/env python3
"""Unified training script for all gesture detection models.

Usage:
    # Quick test
    CUDA_VISIBLE_DEVICES=0 python train.py --model stgcn --mode test
    CUDA_VISIBLE_DEVICES=1 python train.py --model ctrgcn --mode test
    CUDA_VISIBLE_DEVICES=2 python train.py --model mstcn --mode test

    # Full 3-fold CV
    CUDA_VISIBLE_DEVICES=0 python train.py --model stgcn --mode cv
    CUDA_VISIBLE_DEVICES=1 python train.py --model ctrgcn --mode cv
    CUDA_VISIBLE_DEVICES=2 python train.py --model mstcn --mode cv

    # Holdout
    CUDA_VISIBLE_DEVICES=3 python train.py --model stgcn --mode holdout
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "envisionhg-training" / "src"))

from src.data.dataset import (
    GestureSkeletonDataset,
    build_datasets,
    LABEL_MAP_3CLASS,
)
from src.models.stgcn import make_stgcn
from src.models.ctrgcn import make_ctrgcn
from src.models.mstcn import make_mstcn

from data import (
    load_structured_dataset,
    get_speaker_video_map,
    create_speaker_folds,
    create_holdout_split,
    extract_videos_for_speakers,
)

DATA_PATH = Path(__file__).parent / "data" / "landmarks_world_92_structured_v3.npz"
OUTPUT_DIR = Path(__file__).parent / "output"
LABELS = ("Gesture", "NoGesture", "Move")

MODEL_FACTORIES = {
    "stgcn": lambda cfg: make_stgcn(
        num_classes=cfg.get("num_classes", 3),
        dropout=cfg.get("dropout", 0.5),
    ),
    "ctrgcn": lambda cfg: make_ctrgcn(
        num_classes=cfg.get("num_classes", 3),
        base_channels=cfg.get("base_channels", 64),
        dropout=cfg.get("dropout", 0.0),
    ),
    "mstcn": lambda cfg: make_mstcn(
        num_classes=cfg.get("num_classes", 3),
        num_features=cfg.get("num_features", 64),
        num_stages=cfg.get("num_stages", 4),
        num_layers=cfg.get("num_layers", 10),
    ),
}

DEFAULT_CONFIGS = {
    "stgcn": {
        "seq_length": 25, "batch_size": 64, "epochs": 100,
        "lr": 0.1, "optimizer": "sgd", "weight_decay": 1e-4,
        "dropout": 0.5, "num_classes": 3, "patience": 15,
        "oversample_move": 1.5,
    },
    "ctrgcn": {
        "seq_length": 25, "batch_size": 64, "epochs": 100,
        "lr": 0.1, "optimizer": "sgd", "weight_decay": 1e-4,
        "dropout": 0.0, "num_classes": 3, "base_channels": 64,
        "patience": 15, "oversample_move": 1.5,
    },
    "mstcn": {
        "seq_length": 25, "batch_size": 64, "epochs": 100,
        "lr": 0.001, "optimizer": "adam", "weight_decay": 1e-4,
        "num_classes": 3, "num_features": 64, "num_stages": 4,
        "num_layers": 10, "patience": 15, "oversample_move": 1.5,
    },
}


def train_one_epoch(model, loader, optimizer, criterion, device, model_name=""):
    model.train()
    total_loss = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        if model_name == "mstcn" and hasattr(model, 'forward_multistage_loss'):
            outputs = model.forward_multistage_loss(x)
            loss = sum(criterion(out, y) for out in outputs) / len(outputs)
        else:
            logits = model(x)
            loss = criterion(logits, y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item()
        n += 1
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(y.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    bal_acc = balanced_accuracy_score(all_labels, all_preds)

    label_names = {v: k for k, v in LABEL_MAP_3CLASS.items()}
    per_class = {}
    for idx in range(len(LABEL_MAP_3CLASS)):
        mask = all_labels == idx
        if mask.sum() > 0:
            per_class[label_names[idx]] = float((all_preds[mask] == idx).mean())

    return {
        "loss": total_loss / max(n, 1),
        "balanced_accuracy": float(bal_acc),
        "accuracy": float((all_preds == all_labels).mean()),
        "per_class": per_class,
    }


def train_fold(fold_idx, train_sp, val_sp, config, device, output_dir, model_name):
    print(f"\n{'='*70}")
    print(f"[{model_name.upper()}] FOLD {fold_idx+1}: {len(train_sp)} train, {len(val_sp)} val speakers")
    print(f"{'='*70}")

    train_ds, val_ds = build_datasets(
        str(DATA_PATH), train_sp, val_sp, labels=LABELS,
        seq_length=config["seq_length"], label_map=LABEL_MAP_3CLASS,
        oversample_move=config.get("oversample_move", 1.5),
    )
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)} samples")

    train_loader = DataLoader(train_ds, batch_size=config["batch_size"],
                              shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"],
                            shuffle=False, num_workers=4, pin_memory=True)

    model = MODEL_FACTORIES[model_name](config).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {params:,}")

    class_weights = train_ds.get_class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    if config.get("optimizer") == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                     weight_decay=config["weight_decay"])
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"],
                                    momentum=0.9, weight_decay=config["weight_decay"],
                                    nesterov=True)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=1e-6)

    best_bal_acc = 0.0
    patience_counter = 0
    fold_dir = output_dir / f"fold{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(config["epochs"]):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, model_name)
        val_m = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch+1:3d}/{config['epochs']} | "
              f"loss={train_loss:.4f} | val_bal_acc={val_m['balanced_accuracy']:.4f} | "
              f"lr={lr:.6f} | {time.time()-t0:.1f}s")

        if val_m["balanced_accuracy"] > best_bal_acc:
            best_bal_acc = val_m["balanced_accuracy"]
            patience_counter = 0
            torch.save(model.state_dict(), fold_dir / "best_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= config.get("patience", 15):
                print(f"Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(torch.load(fold_dir / "best_model.pt", weights_only=True))
    final = evaluate(model, val_loader, criterion, device)

    print(f"\nBest balanced accuracy: {best_bal_acc:.4f}")
    for cls, acc in final["per_class"].items():
        print(f"  {cls}: {acc:.4f}")

    result = {
        "fold": fold_idx, "model": model_name,
        "best_balanced_accuracy": float(best_bal_acc),
        "per_class": final["per_class"],
        "parameters": params, "config": config,
    }
    with open(fold_dir / "results.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def run_cv(model_name, config, device):
    dataset = load_structured_dataset(str(DATA_PATH))
    speaker_map = get_speaker_video_map(dataset, LABELS, min_length=config["seq_length"])
    folds = create_speaker_folds(speaker_map, n_folds=3)

    output_dir = OUTPUT_DIR / f"{model_name}_cv_{time.strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for i in range(len(folds)):
        val_sp = folds[i]
        train_sp = [s for j, f in enumerate(folds) for s in f if j != i]
        results.append(train_fold(i, train_sp, val_sp, config, device, output_dir, model_name))

    accs = [r["best_balanced_accuracy"] for r in results]
    print(f"\n{'='*70}")
    print(f"[{model_name.upper()}] CV: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
    print(f"{'='*70}")

    summary = {"model": model_name, "mean": float(np.mean(accs)),
               "std": float(np.std(accs)), "per_fold": accs, "config": config}
    with open(output_dir / "cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_holdout(model_name, config, device):
    dataset = load_structured_dataset(str(DATA_PATH))
    speaker_map = get_speaker_video_map(dataset, LABELS, min_length=config["seq_length"])
    train_speakers, test_speakers = create_holdout_split(speaker_map, test_ratio=0.3)

    rng = np.random.default_rng(42)
    n_val = max(1, int(len(train_speakers) * 0.15))
    rng.shuffle(train_speakers)
    val_sp = train_speakers[:n_val]
    train_sp = train_speakers[n_val:]

    output_dir = OUTPUT_DIR / f"{model_name}_holdout_{time.strftime('%Y%m%d_%H%M%S')}"
    train_fold(0, train_sp, val_sp, config, device, output_dir, model_name)

    # Test on held-out speakers
    test_videos, _ = extract_videos_for_speakers(dataset, test_speakers, LABELS, config["seq_length"])
    test_ds = GestureSkeletonDataset(test_videos, seq_length=config["seq_length"], augment=False)
    test_loader = DataLoader(test_ds, batch_size=config["batch_size"], num_workers=4)

    model = MODEL_FACTORIES[model_name](config).to(device)
    model.load_state_dict(torch.load(output_dir / "fold0" / "best_model.pt", weights_only=True))
    criterion = nn.CrossEntropyLoss()
    test_m = evaluate(model, test_loader, criterion, device)

    print(f"\n[{model_name.upper()}] Holdout: {test_m['balanced_accuracy']:.4f}")
    for cls, acc in test_m["per_class"].items():
        print(f"  {cls}: {acc:.4f}")

    result = {"model": model_name, "test_balanced_accuracy": test_m["balanced_accuracy"],
              "per_class": test_m["per_class"], "test_samples": len(test_ds), "config": config}
    with open(output_dir / "holdout_results.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def run_test(model_name, config, device):
    config = {**config, "epochs": 5}
    dataset = load_structured_dataset(str(DATA_PATH))
    speaker_map = get_speaker_video_map(dataset, LABELS, min_length=config["seq_length"])
    folds = create_speaker_folds(speaker_map, n_folds=3)
    val_sp = folds[0]
    train_sp = [s for i, f in enumerate(folds) for s in f if i != 0]
    output_dir = OUTPUT_DIR / f"{model_name}_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    return train_fold(0, train_sp, val_sp, config, device, output_dir, model_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_FACTORIES.keys()), required=True)
    parser.add_argument("--mode", choices=["test", "cv", "holdout"], default="test")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name()})" if torch.cuda.is_available() else ""))

    config = DEFAULT_CONFIGS[args.model].copy()
    if args.epochs: config["epochs"] = args.epochs
    if args.lr: config["lr"] = args.lr
    if args.batch_size: config["batch_size"] = args.batch_size

    print(f"Model: {args.model}, Mode: {args.mode}")

    {"test": run_test, "cv": run_cv, "holdout": run_holdout}[args.mode](
        args.model, config, device
    )


if __name__ == "__main__":
    main()
