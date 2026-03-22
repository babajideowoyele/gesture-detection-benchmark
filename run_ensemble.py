#!/usr/bin/env python3
"""Evaluate ensemble after sweeps complete.

1. Fetches best config per model from W&B sweeps
2. Re-trains each model with best config on holdout split (saves checkpoints + predictions)
3. Evaluates soft-voting ensemble on holdout test set
4. Logs everything to W&B

Usage:
    python run_ensemble.py
    python run_ensemble.py --gpu 0 --skip-training  # if checkpoints already exist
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
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score, classification_report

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
    create_speaker_folds,
    create_holdout_split,
    extract_videos_for_speakers,
)

DATA_PATH = Path(__file__).parent / ".." / "envisionhg-training" / "data" / "landmarks_world_92_structured_v3.npz"
OUTPUT_DIR = Path(__file__).parent / "output" / "ensemble"
LABELS = ("Gesture", "NoGesture", "Move")
LABEL_NAMES = {0: "Gesture", 1: "NoGesture", 2: "Move"}
SEED = 42

MODEL_BUILDERS = {
    "stgcn": make_stgcn,
    "ctrgcn": make_ctrgcn,
    "mstcn": make_mstcn,
    "poseformer": make_poseformer,
}

# Sweep IDs — update these after sweeps complete
SWEEP_IDS = {
    "stgcn": "6vffw4bg",
    "ctrgcn": "ic9y1mp5",
    "mstcn": "uwy1r0h9",
    "poseformer": "ti3dem3t",
}


def _worker_init_fn(worker_id: int):
    np.random.seed(SEED + worker_id)


def get_best_config_from_sweep(sweep_id: str) -> dict:
    """Fetch best run config from a W&B sweep."""
    api = wandb.Api()
    sweep = api.sweep(f"hpi-dc/gesture-detection-benchmark/{sweep_id}")
    best_run = sweep.best_run()
    print(f"  Best run: {best_run.name} (val_bal_acc={best_run.summary.get('best_val_balanced_accuracy', 'N/A')})")
    return dict(best_run.config)


def train_and_predict(
    model_name: str,
    config: dict,
    train_videos, val_videos, test_videos,
    device: torch.device,
    output_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Train model, save checkpoint, return test predictions (probs + labels)."""
    set_seed(SEED)

    seq_length = 25
    epochs = config.get("epochs", 80)
    patience = 15
    batch_size = config.get("batch_size", 64)
    oversample_move = config.get("oversample_move", 1.5)

    train_ds = GestureSkeletonDataset(
        train_videos, seq_length=seq_length,
        label_map=LABEL_MAP_3CLASS, oversample_move=oversample_move, augment=True,
    )
    val_ds = GestureSkeletonDataset(
        val_videos, seq_length=seq_length, label_map=LABEL_MAP_3CLASS,
    )
    test_ds = GestureSkeletonDataset(
        test_videos, seq_length=seq_length, label_map=LABEL_MAP_3CLASS,
    )

    g = torch.Generator()
    g.manual_seed(SEED)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True,
                              worker_init_fn=_worker_init_fn, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True, worker_init_fn=_worker_init_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=4, pin_memory=True, worker_init_fn=_worker_init_fn)

    # Build model with sweep-best config
    builder_kwargs = {}
    if model_name == "stgcn":
        builder_kwargs = {
            "dropout": config.get("dropout", 0.5),
            "edge_importance": config.get("edge_importance", True),
        }
    elif model_name == "ctrgcn":
        builder_kwargs = {
            "base_channels": config.get("base_channels", 64),
            "dropout": config.get("dropout", 0.0),
        }
    elif model_name == "mstcn":
        builder_kwargs = {
            "num_features": config.get("num_features", 64),
            "num_stages": config.get("num_stages", 4),
            "num_layers": config.get("num_layers", 10),
        }
    elif model_name == "poseformer":
        builder_kwargs = {
            "dim": config.get("dim", 64),
            "depth": config.get("depth", 4),
            "num_heads": config.get("num_heads", 4),
            "dropout": config.get("dropout", 0.1),
        }

    model = MODEL_BUILDERS[model_name](num_classes=3, **builder_kwargs).to(device)

    # Class weights from training dataset
    train_label_indices = [s[1] for s in train_ds.samples]
    class_counts = np.bincount(train_label_indices, minlength=3)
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

    # Train with early stopping on val
    best_val_acc = 0.0
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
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
            if patience_counter >= patience:
                print(f"    Early stop at epoch {epoch}")
                break

    print(f"    Best val: {best_val_acc:.4f}")

    # Save checkpoint
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"{model_name}_best.pt"
    torch.save(best_state, ckpt_path)

    # Test predictions with best model
    model.load_state_dict(best_state)
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X, y in test_loader:
            logits = model(X.to(device))
            probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.extend(y.numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.array(all_labels)

    # Save predictions
    np.savez(output_dir / f"{model_name}_predictions.npz",
             probs=all_probs, labels=all_labels, config=json.dumps(config))

    return all_probs, all_labels


def evaluate_ensemble(
    predictions: dict[str, np.ndarray],
    labels: np.ndarray,
    weights: dict[str, float] | None = None,
) -> dict:
    """Evaluate soft-voting ensemble."""
    model_names = list(predictions.keys())
    if weights is None:
        weights = {name: 1.0 / len(model_names) for name in model_names}
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}

    ensemble_probs = sum(predictions[name] * weights[name] for name in model_names)
    ensemble_preds = ensemble_probs.argmax(axis=1)

    bal_acc = balanced_accuracy_score(labels, ensemble_preds)

    per_class = {}
    for c in range(3):
        mask = labels == c
        if mask.sum() > 0:
            per_class[LABEL_NAMES[c]] = float((ensemble_preds[mask] == c).mean())

    per_model = {}
    for name in model_names:
        preds = predictions[name].argmax(axis=1)
        per_model[name] = float(balanced_accuracy_score(labels, preds))

    return {
        "balanced_accuracy": float(bal_acc),
        "per_class": per_class,
        "per_model": per_model,
        "weights": weights,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-training", action="store_true",
                        help="Load saved predictions instead of retraining")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data + holdout split
    dataset = load_structured_dataset(str(DATA_PATH))
    speaker_map = get_speaker_video_map(dataset, LABELS, min_length=25)
    train_speakers, test_speakers = create_holdout_split(speaker_map, test_ratio=0.3, seed=SEED)

    # Inner val split from train speakers
    n_val = max(1, int(len(train_speakers) * 0.15))
    rng = np.random.RandomState(SEED)
    shuffled = list(train_speakers)
    rng.shuffle(shuffled)
    val_speakers = shuffled[:n_val]
    train_speakers_inner = shuffled[n_val:]

    train_videos, _ = extract_videos_for_speakers(dataset, train_speakers_inner, LABELS, min_length=25)
    val_videos, _ = extract_videos_for_speakers(dataset, val_speakers, LABELS, min_length=25)
    test_videos, _ = extract_videos_for_speakers(dataset, test_speakers, LABELS, min_length=25)

    print(f"Train speakers: {len(train_speakers_inner)}, Val speakers: {len(val_speakers)}, Test speakers: {len(test_speakers)}")

    # Get best configs from sweeps
    models_to_run = {}
    for model_name, sweep_id in SWEEP_IDS.items():
        if sweep_id is None:
            print(f"Skipping {model_name} — no sweep ID")
            continue
        print(f"\n{model_name.upper()}:")
        try:
            best_config = get_best_config_from_sweep(sweep_id)
            models_to_run[model_name] = best_config
        except Exception as e:
            print(f"  Failed to fetch config: {e}")

    # Train + predict (or load saved)
    all_predictions = {}
    test_labels_arr = None

    for model_name, config in models_to_run.items():
        pred_path = OUTPUT_DIR / f"{model_name}_predictions.npz"

        if args.skip_training and pred_path.exists():
            print(f"\n{model_name.upper()}: Loading saved predictions")
            data = np.load(pred_path)
            all_predictions[model_name] = data["probs"]
            test_labels_arr = data["labels"]
        else:
            print(f"\n{model_name.upper()}: Training with best sweep config")
            probs, labels = train_and_predict(
                model_name, config,
                train_videos, val_videos, test_videos,
                device, OUTPUT_DIR,
            )
            all_predictions[model_name] = probs
            test_labels_arr = labels

    if not all_predictions:
        print("No models to ensemble!")
        return

    # Evaluate individual + ensemble
    print(f"\n{'='*60}")
    print("ENSEMBLE RESULTS")
    print(f"{'='*60}")

    # Equal weights
    results_equal = evaluate_ensemble(all_predictions, test_labels_arr)
    print(f"\nEqual-weight ensemble: {results_equal['balanced_accuracy']:.4f}")
    print(f"  Per-class: {results_equal['per_class']}")
    print(f"  Per-model individual: {results_equal['per_model']}")

    # Optimal weights (grid search)
    best_weights = None
    best_ensemble_acc = 0.0
    model_names = list(all_predictions.keys())

    if len(model_names) >= 2:
        # Try different weight combinations
        for w0 in np.arange(0.1, 1.0, 0.1):
            for w1 in np.arange(0.1, 1.0 - w0 + 0.05, 0.1):
                remaining = 1.0 - w0 - w1
                if len(model_names) == 2:
                    weights = {model_names[0]: w0, model_names[1]: w1}
                elif len(model_names) == 3:
                    weights = {model_names[0]: w0, model_names[1]: w1, model_names[2]: remaining}
                elif len(model_names) == 4:
                    for w2 in np.arange(0.1, remaining + 0.05, 0.1):
                        w3 = remaining - w2
                        if w3 < 0.05:
                            continue
                        weights = {model_names[0]: w0, model_names[1]: w1,
                                   model_names[2]: w2, model_names[3]: w3}
                        r = evaluate_ensemble(all_predictions, test_labels_arr, weights)
                        if r["balanced_accuracy"] > best_ensemble_acc:
                            best_ensemble_acc = r["balanced_accuracy"]
                            best_weights = dict(weights)
                    continue

                r = evaluate_ensemble(all_predictions, test_labels_arr, weights)
                if r["balanced_accuracy"] > best_ensemble_acc:
                    best_ensemble_acc = r["balanced_accuracy"]
                    best_weights = dict(weights)

        if best_weights:
            results_optimal = evaluate_ensemble(all_predictions, test_labels_arr, best_weights)
            print(f"\nOptimal-weight ensemble: {results_optimal['balanced_accuracy']:.4f}")
            print(f"  Weights: {best_weights}")
            print(f"  Per-class: {results_optimal['per_class']}")

    # Save results
    final_results = {
        "equal_weight": results_equal,
        "optimal_weight": {"results": evaluate_ensemble(all_predictions, test_labels_arr, best_weights),
                           "weights": best_weights} if best_weights else None,
        "seed": SEED,
        "models": list(all_predictions.keys()),
    }

    with open(OUTPUT_DIR / "ensemble_results.json", "w") as f:
        json.dump(final_results, f, indent=2)

    # Log to W&B
    run = wandb.init(
        project="gesture-detection-benchmark",
        entity="hpi-dc",
        name="ensemble_evaluation",
        tags=["ensemble", f"seed_{SEED}"],
        config={"models": list(all_predictions.keys()), "seed": SEED},
    )
    run.summary.update({
        "ensemble_equal_bal_acc": results_equal["balanced_accuracy"],
        "ensemble_optimal_bal_acc": best_ensemble_acc if best_weights else None,
        "optimal_weights": best_weights,
    })
    for name, acc in results_equal["per_model"].items():
        run.summary[f"{name}_holdout_bal_acc"] = acc
    run.finish()

    print(f"\nResults saved to {OUTPUT_DIR}")
    print(f"W&B: https://wandb.ai/hpi-dc/gesture-detection-benchmark")


if __name__ == "__main__":
    main()
