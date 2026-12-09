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

## Known issue: row count in the paper
The 442,431-row file analysed in the paper (Table `tab:dataset-rows`) contains the Day and Rain
rows twice: per-condition checkpoints were cumulative within each Kaggle session and all four
were concatenated. `--mode published` reproduces that file exactly; `--mode clean` keeps one row
per (image, step), which gives 293,046 rows for the released checkpoints
(Day 68,109; Night 68,840; Rain 81,276; Fog 74,821).

Night noise is seeded per (image, step) (`operators.step_rng`), so runs are reproducible and any single row can be regenerated without replaying its trajectory (used by the BRISQUE/NIQE and cross-detector experiments). The original run was unseeded.
