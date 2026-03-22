# Experiment Plan

## Phase 1: Infrastructure (Week 1)
- [ ] Set up PyTorch data loader wrapping EnvisionHG NPZ data
- [ ] Implement skeleton graph reshaping (92 flat → 23 joints × 4 coords)
- [ ] Port speaker-independent CV splits from envisionhg-training
- [ ] Verify baseline reproduction: CNN 61.15%, LightGBM 68.98% (balanced acc)
- [ ] Set up W&B project: `hpi-dc/gesture-detection-benchmark`

## Phase 2: GCN Models (Week 2-3)
- [ ] ST-GCN baseline (Yan et al. 2018) — direct comparison to Ghaleb et al.
- [ ] CTR-GCN (Chen et al. 2021) — channel-topology refinement
- [ ] 3-fold speaker-independent CV for both
- [ ] Holdout evaluation (115 train / 35 test speakers)
- [ ] Compare: does skeleton topology help over flat 1D CNN?

## Phase 3: Action Segmentation (Week 3-4)
- [ ] MS-TCN++ (Li et al. 2020) — full sequence, no sliding window
- [ ] ASFormer (Yi et al. 2021) — transformer-based segmentation
- [ ] Reformat data as continuous sequences (not windowed clips)
- [ ] Compare: does removing fixed window size improve boundary detection?

## Phase 4: Transformer Models (Week 4-5)
- [ ] PoseFormer (Zheng et al. 2021) — temporal attention on pose
- [ ] MotionBERT (Zhu et al. 2023) — pre-trained, fine-tuned
- [ ] Compare: does pre-training on action datasets transfer to gesture?

## Phase 5: Pose Estimation Comparison (Week 5-6)
- [ ] Extract poses with ViTPose on all 7 corpora
- [ ] Extract poses with DWPose on all 7 corpora
- [ ] Re-run best model(s) on ViTPose features vs MediaPipe features
- [ ] Compare: does better pose estimation improve gesture detection?

## Phase 6: Multimodal (Week 6-7)
- [ ] Extract speech features (openSMILE, wav2vec2) from audio tracks
- [ ] Late fusion: skeleton model + speech model
- [ ] Compare: does audio help? (cf. Ghaleb et al. 2024b)

## Phase 7: Analysis & Writing (Week 7-8)
- [ ] Ablation: face joints vs body joints vs hand joints
- [ ] Error analysis: which gestures do GCNs catch that CNN misses?
- [ ] Cross-corpus generalization analysis
- [ ] Per-corpus breakdown tables
- [ ] Write paper

## Key Research Questions

1. **Topology**: Does modeling skeleton graph structure (GCN) outperform flat feature vectors (CNN/LightGBM) for co-speech gesture detection?
2. **Temporal modeling**: Do action segmentation models (MS-TCN++, ASFormer) that process full sequences outperform sliding window approaches?
3. **Pre-training**: Does pre-training on action recognition datasets (MotionBERT) transfer to the more subtle task of co-speech gesture detection?
4. **Pose estimation**: Does higher-accuracy pose estimation (ViTPose) improve downstream gesture detection, or is MediaPipe sufficient?
5. **Multimodality**: How much does adding speech features improve detection? (replicating Ghaleb et al. 2024b on our multi-corpus data)
6. **Generalization**: Which methods generalize best across corpora, languages, and recording conditions?

## Comparison with Ghaleb et al. (2024)

Key differences from Ghaleb's ST-GCN work:
- **Task**: Binary/ternary gesture detection (gesture/move/no-gesture) vs gesture *phase* segmentation (stroke/prep/retract/hold)
- **Scale**: 7 corpora, 150 speakers, 32K events vs single corpus
- **Evaluation**: Speaker-independent splits vs random splits
- **Pose source**: MediaPipe world landmarks vs OpenPose (we also test ViTPose)
- **Multimodal**: We add speech features following their 2024b recommendation

## Compute Budget

- 8x NVIDIA RTX A6000 (48GB each)
- Estimated per-model: 3-fold CV ~6-12 hours, holdout ~2-4 hours
- Full benchmark (6 models × CV + holdout + sweep): ~2 weeks GPU time
- Can parallelize across 8 GPUs
