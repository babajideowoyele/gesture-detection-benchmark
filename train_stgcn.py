#!/usr/bin/env python3
"""Train ST-GCN for co-speech gesture detection.

Usage:
    # Quick test (1 fold, few epochs)
    CUDA_VISIBLE_DEVICES=0 python train_stgcn.py --mode test

    # Full 3-fold cross-validation
    CUDA_VISIBLE_DEVICES=0 python train_stgcn.py --mode cv

    # Holdout evaluation (70/30 speaker-independent)
    CUDA_VISIBLE_DEVICES=0 python train_stgcn.py --mode holdout

    # W&B sweep
    CUDA_VISIBLE_DEVICES=0 python train_stgcn.py --mode sweep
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
from sklearn.metrics import balanced_accuracy_score, classification_report

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[0] / ".." / "envisionhg-training" / "src"))

from src.data.dataset import (
    GestureSkeletonDataset,
    build_datasets,
    LABEL_MAP_3CLASS,
)
from src.models.stgcn import make_stgcn

# Reuse speaker split utilities from envisionhg-training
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


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    n_batches = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item()
        n_batches += 1

        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    bal_acc = balanced_accuracy_score(all_labels, all_preds)
    accuracy = (all_preds == all_labels).mean()

    # Per-class accuracy
    label_names = {v: k for k, v in LABEL_MAP_3CLASS.items()}
    per_class = {}
    for cls_idx in range(len(LABEL_MAP_3CLASS)):
        mask = all_labels == cls_idx
        if mask.sum() > 0:
            per_class[label_names[cls_idx]] = float((all_preds[mask] == cls_idx).mean())

    return {
        "loss": total_loss / max(n_batches, 1),
        "balanced_accuracy": float(bal_acc),
        "accuracy": float(accuracy),
        "per_class": per_class,
        "predictions": all_preds,
        "labels": all_labels,
    }


def train_fold(
    fold_idx: int,
    train_speakers: list,
    val_speakers: list,
    config: dict,
    device: torch.device,
    output_dir: Path,
    use_wandb: bool = False,
) -> dict:
    """Train one fold of cross-validation."""
    print(f"\n{'='*70}")
    print(f"FOLD {fold_idx + 1}: {len(train_speakers)} train speakers, "
          f"{len(val_speakers)} val speakers")
    print(f"{'='*70}")

    # Build datasets
    train_ds, val_ds = build_datasets(
        str(DATA_PATH),
        train_speakers,
        val_speakers,
        labels=LABELS,
        seq_length=config["seq_length"],
        label_map=LABEL_MAP_3CLASS,
        oversample_move=config.get("oversample_move", 1.5),
    )

    print(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

    train_loader = DataLoader(
        train_ds,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Model
    model = make_stgcn(
        num_classes=config.get("num_classes", 3),
        dropout=config.get("dropout", 0.5),
        edge_importance=config.get("edge_importance", True),
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {param_count:,}")

    # Loss with class weights
    class_weights = train_ds.get_class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    # Optimizer
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.get("lr", 0.1),
        momentum=0.9,
        weight_decay=config.get("weight_decay", 1e-4),
        nesterov=True,
    )

    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=1e-6
    )

    # Training loop
    best_bal_acc = 0.0
    patience_counter = 0
    patience = config.get("patience", 15)

    for epoch in range(config["epochs"]):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch+1:3d}/{config['epochs']} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_bal_acc={val_metrics['balanced_accuracy']:.4f} | "
            f"lr={lr:.6f} | "
            f"{elapsed:.1f}s"
        )

        if use_wandb:
            import wandb
            wandb.log({
                f"fold{fold_idx}/train_loss": train_loss,
                f"fold{fold_idx}/val_loss": val_metrics["loss"],
                f"fold{fold_idx}/val_bal_acc": val_metrics["balanced_accuracy"],
                f"fold{fold_idx}/lr": lr,
                "epoch": epoch,
            })

        # Early stopping
        if val_metrics["balanced_accuracy"] > best_bal_acc:
            best_bal_acc = val_metrics["balanced_accuracy"]
            patience_counter = 0
            # Save best model
            fold_dir = output_dir / f"fold{fold_idx}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), fold_dir / "best_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Load best and evaluate
    model.load_state_dict(torch.load(fold_dir / "best_model.pt", weights_only=True))
    final_metrics = evaluate(model, val_loader, criterion, device)

    print(f"\nFold {fold_idx+1} best balanced accuracy: {best_bal_acc:.4f}")
    for cls_name, acc in final_metrics["per_class"].items():
        print(f"  {cls_name}: {acc:.4f}")

    # Save results
    results = {
        "fold": fold_idx,
        "best_balanced_accuracy": float(best_bal_acc),
        "final_metrics": {
            k: v for k, v in final_metrics.items()
            if k not in ("predictions", "labels")
        },
        "train_speakers": len(train_speakers),
        "val_speakers": len(val_speakers),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "config": config,
    }
    with open(fold_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


def run_cv(config: dict, device: torch.device, use_wandb: bool = False):
    """Run full speaker-independent cross-validation."""
    print("Loading dataset...")
    dataset = load_structured_dataset(str(DATA_PATH))
    speaker_map = get_speaker_video_map(dataset, LABELS, min_length=config["seq_length"])
    folds = create_speaker_folds(speaker_map, n_folds=config.get("n_folds", 3))
    all_speakers = list(speaker_map.keys())

    print(f"Total speakers: {len(all_speakers)}")
    print(f"Folds: {[len(f) for f in folds]}")

    output_dir = OUTPUT_DIR / f"stgcn_cv_{time.strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    fold_results = []
    for fold_idx in range(len(folds)):
        val_speakers = folds[fold_idx]
        train_speakers = [s for i, f in enumerate(folds) for s in f if i != fold_idx]
        result = train_fold(
            fold_idx, train_speakers, val_speakers, config, device, output_dir, use_wandb
        )
        fold_results.append(result)

    # Summary
    bal_accs = [r["best_balanced_accuracy"] for r in fold_results]
    mean_acc = np.mean(bal_accs)
    std_acc = np.std(bal_accs)
    print(f"\n{'='*70}")
    print(f"CV RESULTS: {mean_acc:.4f} +/- {std_acc:.4f} balanced accuracy")
    print(f"Per-fold: {[f'{a:.4f}' for a in bal_accs]}")
    print(f"{'='*70}")

    summary = {
        "mean_balanced_accuracy": float(mean_acc),
        "std_balanced_accuracy": float(std_acc),
        "per_fold": bal_accs,
        "config": config,
    }
    with open(output_dir / "cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def run_holdout(config: dict, device: torch.device, use_wandb: bool = False):
    """Run holdout evaluation (70/30 speaker-independent split)."""
    print("Loading dataset...")
    dataset = load_structured_dataset(str(DATA_PATH))
    speaker_map = get_speaker_video_map(dataset, LABELS, min_length=config["seq_length"])
    train_speakers, test_speakers = create_holdout_split(speaker_map, test_ratio=0.3)

    print(f"Train speakers: {len(train_speakers)}, Test speakers: {len(test_speakers)}")

    # Carve inner validation from train (15%)
    rng = np.random.default_rng(42)
    n_val = max(1, int(len(train_speakers) * 0.15))
    rng.shuffle(train_speakers)
    val_speakers = train_speakers[:n_val]
    train_speakers_inner = train_speakers[n_val:]

    output_dir = OUTPUT_DIR / f"stgcn_holdout_{time.strftime('%Y%m%d_%H%M%S')}"
    result = train_fold(
        0, train_speakers_inner, val_speakers, config, device, output_dir, use_wandb
    )

    # Evaluate on held-out test set
    print("\n--- Evaluating on held-out test set ---")
    test_videos, _ = extract_videos_for_speakers(
        dataset, test_speakers, LABELS, min_length=config["seq_length"]
    )
    test_ds = GestureSkeletonDataset(
        test_videos, seq_length=config["seq_length"], augment=False
    )
    test_loader = DataLoader(test_ds, batch_size=config["batch_size"], num_workers=4)

    fold_dir = output_dir / "fold0"
    model = make_stgcn(num_classes=config.get("num_classes", 3), dropout=0.0).to(device)
    model.load_state_dict(torch.load(fold_dir / "best_model.pt", weights_only=True))

    criterion = nn.CrossEntropyLoss()
    test_metrics = evaluate(model, test_loader, criterion, device)

    print(f"\nHoldout test balanced accuracy: {test_metrics['balanced_accuracy']:.4f}")
    for cls_name, acc in test_metrics["per_class"].items():
        print(f"  {cls_name}: {acc:.4f}")

    holdout_results = {
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "test_accuracy": test_metrics["accuracy"],
        "per_class": test_metrics["per_class"],
        "test_speakers": len(test_speakers),
        "test_samples": len(test_ds),
        "config": config,
    }
    with open(output_dir / "holdout_results.json", "w") as f:
        json.dump(holdout_results, f, indent=2)

    return holdout_results


def run_quick_test(config: dict, device: torch.device):
    """Quick sanity check — 1 fold, 5 epochs."""
    config = {**config, "epochs": 5, "n_folds": 3}

    print("Loading dataset...")
    dataset = load_structured_dataset(str(DATA_PATH))
    speaker_map = get_speaker_video_map(dataset, LABELS, min_length=config["seq_length"])
    folds = create_speaker_folds(speaker_map, n_folds=3)

    val_speakers = folds[0]
    train_speakers = [s for i, f in enumerate(folds) for s in f if i != 0]

    output_dir = OUTPUT_DIR / "stgcn_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    return train_fold(0, train_speakers, val_speakers, config, device, output_dir)


def get_default_config() -> dict:
    return {
        "seq_length": 25,
        "batch_size": 64,
        "epochs": 100,
        "lr": 0.1,
        "weight_decay": 1e-4,
        "dropout": 0.5,
        "num_classes": 3,
        "edge_importance": True,
        "oversample_move": 1.5,
        "patience": 15,
        "n_folds": 3,
    }


def main():
    parser = argparse.ArgumentParser(description="Train ST-GCN for gesture detection")
    parser.add_argument("--mode", choices=["test", "cv", "holdout", "sweep"],
                        default="test", help="Training mode")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    device = torch.device(f"cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    config = get_default_config()
    if args.epochs:
        config["epochs"] = args.epochs
    if args.batch_size:
        config["batch_size"] = args.batch_size
    if args.lr:
        config["lr"] = args.lr

    if args.wandb:
        import wandb
        wandb.init(project="gesture-detection-benchmark", config=config,
                   name=f"stgcn_{args.mode}")

    if args.mode == "test":
        run_quick_test(config, device)
    elif args.mode == "cv":
        run_cv(config, device, use_wandb=args.wandb)
    elif args.mode == "holdout":
        run_holdout(config, device, use_wandb=args.wandb)

    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
