# src/ — reusable library code

| Module | Paper |
|---|---|
| `dataset/` | §III — benchmark construction; see `dataset/README.md` |
| `features/` | §IV-A/B — 11 base + 5 composite features; see `features/README.md` |
| `degradation/` | §IV-C/D — degradation, YOLOv11n labels; see `degradation/README.md` |
| `models/` | §IV-E — Random Forest risk model (Logistic Regression comparison, §VI); §V-C hyperparameters; §V-D pre-processing |
| `baselines/` | §V-F — BRISQUE and NIQE via `pyiqa` |
| `evaluation/` | §V-E — five-seed image-level GroupKFold, leave-one-weather-out; §V-G metrics; §V-H threshold calibration |
