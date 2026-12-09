# src/degradation — paper §IV-C, §IV-D, §VI-A

```bash
python -m src.degradation.run   --benchmark /path/Master_Dataset --out outputs/degradation
python -m src.degradation.merge --rows outputs/degradation --mode published   # paper numbers
python -m src.degradation.merge --rows outputs/degradation --mode clean       # one row per (image, step)
```

| Paper | Value | Code |
|---|---|---|
| Δ, D_max | 0.01, 3,000 | `run.STEP_SIZE`, `run.MAX_STEPS` |
| Detector | YOLOv11n, conf 0.20, IoU 0.7, 640 | `run.FailureDetector` |
| τ_soft | 0.30 | `labels.TAU_SOFT` |
| Outcome | hard / soft / success | `labels.outcome` |
| Stop | 10 consecutive failures | `labels.CONSECUTIVE_FAIL_STOP` |
| Rain | ⌊600ℓ⌋ streaks + scatter ∝ ℓ | `operators.apply_rain` |
| Fog | depth-weighted near-white fog, contrast ↓, blur kernel ∝ ℓ | `operators.apply_fog` |
| Night | −60ℓ, N(0, 25ℓ) noise, headlights ℓ > 0.3 | `operators.apply_night` |

`--mode published` builds the 442,431-row table analysed in the paper; `--mode clean` keeps one row per (image, step). See "Data and reproducibility notes" in the top-level README.md.

Night noise is seeded per (image, step) (`operators.step_rng`), so any single row can be regenerated on its own.
