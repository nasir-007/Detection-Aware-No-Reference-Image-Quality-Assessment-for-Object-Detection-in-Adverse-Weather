# Detection-Aware No-Reference Image Quality Assessment for Object Detection in Adverse-Weather Driving

[![DOI](https://img.shields.io/badge/DOI-10.1109%2FACCESS.2026.3759791-blue)](https://doi.org/10.1109/ACCESS.2026.3759791)

Official code for the paper published in *IEEE Access*.

> Md. Nasir Uddin, F M Javed Mehedi Shamrat, Rayed Ghazawi, Mazen Omar Khairo, Xujuan Zhou.
> *IEEE Access*, 2026. DOI: [10.1109/ACCESS.2026.3759791](https://doi.org/10.1109/ACCESS.2026.3759791)

## Overview
A detection-aware NR-IQA framework that predicts object-detector failure from a single image,
before the detector runs. Sixteen interpretable descriptors (11 base + 5 physics-motivated
composite) are mapped to a failure-risk score by a Random Forest trained on YOLOv11n outcomes
collected under progressive, condition-specific degradation (Day, Night, Rain, Fog).

## Method at a glance
| Stage | Paper | Code |
|---|---|---|
| Benchmark: 6 public sources, YOLOv8n selection (Stage 1 conf 0.50 → 1,503 images; Stage 2 conf 0.20 → 1,980), 4 conditions × 4 distance zones, MD5 + perceptual dedup | §III | `src/dataset/` |
| 11 base + 5 composite no-reference features | §IV-A, §IV-B | `src/features/` |
| Progressive degradation (Δ = 0.01, ≤ 3,000 steps), YOLOv11n outcome, τ_soft = 0.30, stop after 10 consecutive failures | §IV-C, §IV-D | `src/degradation/` |
| Random Forest (200 trees, depth 8, balanced) and Logistic Regression | §V-D | `src/models/` |
| Image-level GroupKFold × 5 seeds, LOWO, thresholds, bootstrap, paired tests | §V-E – §V-H | `src/evaluation/` |
| BRISQUE / NIQE on an 8,000-row stratified subsample | §V-E | `src/baselines/` |
| Every table and analysis of §VI | §VI | `experiments/01`–`12` |
| Figures 2–5 | §VI | `figures/make_figures.py` |

## Repository structure
```
.
├── configs/dataset_sources.yaml   # the six source datasets (Kaggle paths) and selection settings
├── src/
│   ├── dataset/        # §III  benchmark construction          (outputs/: Stage 1 = 1,503, Stage 2 = 1,980)
│   ├── features/       # §IV-A/B 16 features
│   ├── degradation/    # §IV-C/D degradation + YOLOv11n labels  (outputs/: 442,431-row merge)
│   ├── models/         # §V-D  RF / LR
│   ├── baselines/      # §V-E  BRISQUE, NIQE, stratified subsample
│   └── evaluation/     # §V    CV, LOWO, thresholds, bootstrap, cross-detector
├── experiments/        # §VI   01_main_results … 12_tau_soft_sensitivity (outputs/: original-run renders)
├── figures/            # make_figures.py → Figs. 2–5
├── scripts/run_pipeline.sh        # full reproduction in paper order
├── notebooks/run_dataset_build.ipynb   # Kaggle runner for the benchmark build
├── data/  results/     # download instructions / generated outputs (git-ignored)
├── paper/latex/        # final accepted LaTeX source
├── requirements.txt
└── CITATION.cff
```

## Quick start
```bash
pip install -r requirements.txt
bash scripts/run_pipeline.sh                         # MODE=published (default) or MODE=clean
IDDAW=/data/IDDAW LIGHT_TREES=N LIGHT_DEPTH=D bash scripts/run_pipeline.sh   # include §VI IDD-AW and latency
```
Source datasets must be available at the paths in `configs/dataset_sources.yaml` (the defaults are
Kaggle input paths). Experiments were run on Kaggle (NVIDIA T4/P100) with Python 3.12.

## Data
Benchmark images and CSVs: https://doi.org/10.5281/zenodo.21850194 (see `data/README.md`).

## Reproducibility notes
* **Published vs clean table.** The table analysed in the paper (442,431 rows) contains the Day
  and Rain trajectories twice because cumulative checkpoints were concatenated. `MODE=published`
  rebuilds that file exactly, and `MODE=clean` keeps one copy (293,046 rows). Details are in
  `src/degradation/README.md`.
* **What has been checked.** Main results, baselines, LOWO, thresholds, bootstrap CI, τ_soft
  sweep, cross-detector and IDD-AW numbers match the saved outputs of the original runs
  (renders in `experiments/outputs/`). The ablation, importance, latency and gating values were
  not found in the original notebooks. The scripts implement the protocol stated in the
  paper, but these values have not been reproduced yet. See `experiments/README.md`.
* Night noise is seeded per (image, step); the original run was unseeded.

## Citation
```bibtex
@article{uddin2026detectionaware,
  author  = {Uddin, Md. Nasir and Shamrat, F M Javed Mehedi and Ghazawi, Rayed and Khairo, Mazen Omar and Zhou, Xujuan},
  title   = {Detection-Aware No-Reference Image Quality Assessment for Object Detection in Adverse-Weather Driving},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3759791}
}
```
