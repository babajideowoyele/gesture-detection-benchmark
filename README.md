# Gesture Detection Benchmark

Systematic benchmark of modern skeleton-based methods for co-speech gesture detection across multiple corpora.

## Motivation

Current co-speech gesture detection tools (e.g., [EnvisionHGdetector](https://github.com/WimPouw/envisionhgdetector)) use 1D CNNs or gradient boosting on sliding windows of pose landmarks. Meanwhile, the action recognition community has moved to graph convolutional networks, temporal transformers, and action segmentation models that better capture skeleton topology and long-range temporal dependencies. This project bridges that gap by benchmarking these modern approaches on co-speech gesture detection.

## Methods

### Pose Estimation (upstream comparison)
| Method | Type | Notes |
|--------|------|-------|
| MediaPipe Holistic | Lightweight, CPU-only | Current EnvisionHG baseline |
| ViTPose | Vision Transformer | SOTA accuracy, GPU required |
| DWPose | Distilled whole-body | Good accuracy/speed tradeoff |
| RTMPose | Real-time | Fast, moderate accuracy |

### Gesture Detection Models
| Method | Category | Reference |
|--------|----------|-----------|
| 1D Residual CNN | Sliding window | EnvisionHGdetector (Pouw et al.) |
| LightGBM | Engineered features | EnvisionHGdetector (Pouw et al.) |
| ST-GCN | Spatial-temporal GCN | Yan et al. 2018; Ghaleb et al. 2024 |
| CTR-GCN | Channel-topology refinement | Chen et al. 2021 |
| MS-TCN++ | Action segmentation | Li et al. 2020 |
| ASFormer | Transformer segmentation | Yi et al. 2021 |
| PoseFormer | Temporal transformer | Zheng et al. 2021 |
| MotionBERT | Pre-trained pose transformer | Zhu et al. 2023 |

### Multimodal Extensions
| Extension | Reference |
|-----------|-----------|
| + Speech features (audio) | Ghaleb et al. 2024b |
| + Facial action units | Exploratory |

## Dataset

Training and evaluation on the EnvisionHG multi-corpus dataset (7 corpora, 150 speakers):

| Corpus | Gesture | Move | NoGesture | Language |
|--------|---------|------|-----------|----------|
| M3D | 749 | 0 | 802 | English |
| SaGA | 1,374 | 106 | 1,021 | German |
| SaGA++ | 1,729 | 161 | 1,021 | German |
| ECOLANG | 7,440 | 0 | 10,185 | French |
| ZHUBO | 172 | 0 | 2,242 | Chinese |
| MULTISIMO | 2,376 | 540 | 1,286 | English |
| GESRes | 2,056 | 28 | 308 | English |
| **Total** | **15,896** | **835** | **15,844** | |

Evaluation protocol: speaker-independent 3-fold cross-validation + 70/30 holdout (115 train / 35 test speakers).

## Baselines (from EnvisionHGdetector)

| Model | Config | Balanced Accuracy | Gesture Acc | NoGesture Acc |
|-------|--------|-------------------|-------------|---------------|
| LightGBM | default | 68.98% | 67.5% | 70.5% |
| CNN | default | 61.15% | 74.7% | 55.4% |

## Project Structure

```
gesture-detection-benchmark/
├── configs/                  # Model and experiment configs (YAML)
│   ├── stgcn_default.yaml
│   ├── ctrgcn_default.yaml
│   ├── mstcn_default.yaml
│   ├── asformer_default.yaml
│   └── poseformer_default.yaml
├── src/
│   ├── models/               # Model implementations
│   │   ├── stgcn.py
│   │   ├── ctrgcn.py
│   │   ├── mstcn.py
│   │   ├── asformer.py
│   │   ├── poseformer.py
│   │   └── skeleton_graph.py # Shared adjacency matrix definitions
│   ├── training/             # Training loops and evaluation
│   │   ├── trainer.py
│   │   └── metrics.py
│   ├── data/                 # Data loading and preprocessing
│   │   ├── dataset.py
│   │   ├── skeleton.py       # Skeleton topology and reshaping
│   │   └── augmentation.py   # Skeleton-specific augmentations
│   ├── pose_estimation/      # Pose estimator comparison
│   │   ├── vitpose.py
│   │   ├── dwpose.py
│   │   └── compare.py
│   └── evaluation/           # Analysis and visualization
│       ├── benchmark.py
│       ├── ablation.py
│       └── plots.py
├── scripts/                  # Run scripts
│   ├── run_benchmark.sh
│   ├── run_sweep.sh
│   └── extract_poses.sh
├── paper/                    # Manuscript drafts
└── requirements.txt
```

## Hardware

- 8x NVIDIA RTX A6000 (48GB VRAM each)
- Experiments tracked with [Weights & Biases](https://wandb.ai/hpi-dc/)

## Related Work

- [EnvisionHGdetector](https://github.com/WimPouw/envisionhgdetector) — CNN/LightGBM baseline (Pouw et al.)
- [EnvisionHG Training](https://github.com/babajideowoyele/envisionhg-training) — Training pipeline with Bayesian hyperparameter search
- Ghaleb et al. (2024) — ST-GCN for gesture phase detection
- Ghaleb et al. (2024b) — Leveraging speech for gesture detection

## Authors

- Babajide Owoyele (HPI)
- Wim Pouw
- Sharjeel Shaikh
