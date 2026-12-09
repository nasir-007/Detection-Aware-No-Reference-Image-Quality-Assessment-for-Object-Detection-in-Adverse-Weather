# src/ — reusable library code

| Module | Paper |
|---|---|
| `dataset/` | §III — Stage 1 object-aware selection; Stage 2 MD5 deduplication and refinement; distance zones (Close/Mid/Long/Far) |
| `features/` | §IV-A — 11 base NR features (statistical, structural, spectral); §IV-B — 5 composite features |
| `degradation/` | §IV-C — condition-specific progressive degradation (Δ = 0.01, D_max = 3,000); §IV-D — detection-outcome label |
| `models/` | §IV-E — Random Forest risk model (Logistic Regression comparison, §VI); §V-C hyperparameters; §V-D pre-processing |
| `baselines/` | §V-F — BRISQUE and NIQE via `pyiqa` |
| `evaluation/` | §V-E — five-seed image-level GroupKFold, leave-one-weather-out; §V-G metrics; §V-H threshold calibration |
