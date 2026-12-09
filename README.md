# Detection-Aware No-Reference Image Quality Assessment for Object Detection in Adverse Weather Driving

Code for the IEEE Access paper (manuscript ID Access-2026-56294). Citation/DOI: _TODO_.

## Repository layout
| Path | Paper section |
|---|---|
| `src/dataset/` | §III benchmark construction (1,980 images, 4 conditions × 4 zones) |
| `src/features/` | §IV-A/B 11 base + 5 composite NR features |
| `src/degradation/` | §IV-C/D progressive degradation, YOLOv11n failure labels |
| `src/models/` | §IV-E Random Forest risk model |
| `src/baselines/` | BRISQUE / NIQE (pyiqa) |
| `src/evaluation/` | GroupKFold, LOWO, metrics, threshold calibration |
| `experiments/` | one entry per result in §VI |
| `figures/` | figure regeneration |
| `notebooks/kaggle_original/` | original Kaggle notebooks (provenance) |
| `paper/latex/` | final accepted LaTeX source |
| `paper/history/` | earlier versions (initial submission, R1 revision) |

Status: code upload in progress.
