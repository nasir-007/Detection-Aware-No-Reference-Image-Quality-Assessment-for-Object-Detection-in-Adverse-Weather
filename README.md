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

## Data and reproducibility notes
* **Row count.** The 442,431-row table analysed in the paper contains the Day and Rain
  trajectories twice: per-condition checkpoints were cumulative within each Kaggle session
  (`ck_Night` = Day + Night, `ck_Fog` = Rain + Fog) and all four were concatenated. `MODE=published`
  rebuilds that file exactly; `MODE=clean` keeps one copy per (image, step), 293,046 rows
  (Day 68,109; Night 68,840; Rain 81,276; Fog 74,821).
* **Main-table spread.** AUC 0.8909 ± 0.0045 and AP 0.6122 ± 0.0106 are the seed-42, 5-fold
  values (std ddof 0); over 25 runs (ddof 1) they are 0.8909 ± 0.0046 and 0.6121 ± 0.0101.
  F1 and per-condition AUC are the 25-run values.
* **Night noise** is seeded per (image, step); the original run was unseeded.
* **Parameters not given in the paper.** The "light RF" of `tab:latency` (`--light-trees`, `--light-depth`)
  and the escalation τ (default 0.426, Youden) are passed explicitly.

### Comparison with the original runs

Checked against the saved outputs of the original notebooks (`experiments/outputs/` holds renders of the
matching cells; nothing there is regenerated).

| Paper value | Original notebook output | Status |
|---|---|---|
| AUC 0.8909 ± 0.0045, AP 0.6122 ± 0.0106 | 0.8909 ± 0.0045 / 0.6122 ± 0.0106 at seed 42 (std ddof 0); 25 runs: 0.8909 ± 0.0046 / 0.6121 ± 0.0101 | matches (seed-42 view) |
| F1 0.5978 ± 0.0055; Day/Night/Rain/Fog 0.8942/0.8553/0.8883/0.8934 | identical (25 runs) | matches |
| Bootstrap CI [0.886, 0.894] | pooled OOF 0.8906, [0.8863, 0.8944] | matches |
| Baselines 0.8809 / 0.8817 / 0.7775 / 0.7357 / 0.6330 and per-condition table | identical (seed 42) | matches |
| LOWO 0.8509/0.7394/0.8790/0.6188, mean 0.7720 / 0.4037 | identical | matches |
| Thresholds 0.426 (TPR 0.900, FPR 0.264) / 0.639 (recall 0.743) / 0.295 | 0.4257 / 0.6390 / 0.2949 | matches |
| τ_soft sweep 11.88–25.34 %, AUC 0.9001–0.8848 | identical | matches |
| Redundancy 0.8901 / 0.8901, r(sharpness, blur) = −0.3520 | identical | matches |
| Cross-detector 0.8635 ± 0.0100, quantile 0.866 / 0.748 / 0.773, κ 0.5784 / 0.0174 / 0.0048 | identical | matches |
| IDD-AW pooled 0.631, Fog 0.538, LowLight 0.628, NIQE 0.695; 928 frames, 140 sequences | identical | matches |
| Ablation table (0.8895, 0.8896, 0.8861, 0.8835, 0.8587, 0.8487, 0.8063) | **not found** in any notebook | unverified |
| Composite significance (0.8806 vs 0.8816; LR 0.8299 vs 0.8243) | **not found** | unverified |
| Feature importance table (0.181, 0.133, …) | **not found** | unverified |
| Latency table (69.6 … 8.8 ms, r 0.85–0.89) | **not found** | unverified |
| Gating 94.6 % / 89.9 %, ~20 % / ~17 % skipped; escalation 87–91 %, median 9 steps | **not found** | unverified |

The scripts implement the protocol that the paper describes for the unverified rows; their
output is the first independent computation of those values. Where the paper does not state a
parameter (the "light RF" of `tab:latency`, the τ used for escalation), it is a required
argument or an explicit default, not a guess presented as the paper's value.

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
