# experiments/

One script per result reported in §VI. Run from the repository root; every script writes to
`--out` (default `results/`). `TABLE` is `experiment_published.csv` (442,431 rows, the file
analysed in the paper) or `experiment_clean.csv` (293,046 rows), both from
`python -m src.degradation.merge` (see the top-level README.md).

The whole chain, in paper order, is `scripts/run_pipeline.sh`. Individual steps:

```bash
python experiments/01_main_results.py         --table TABLE      # writes 01_oof_seed42.csv, used by 07/09
python -m src.baselines.iqa                   --table TABLE --benchmark BENCH --out results/sampled_with_baselines.csv
python experiments/02_baselines.py            --sample results/sampled_with_baselines.csv
python experiments/03_lowo.py                 --table TABLE
python experiments/04_feature_correlation.py  --table TABLE
python experiments/05_ablation.py             --table TABLE --sample results/sampled_with_baselines.csv
python experiments/06_feature_importance.py   --table TABLE
python experiments/07_thresholds.py           --oof results/01_oof_seed42.csv
python experiments/08_latency.py              --table TABLE --benchmark BENCH --light-trees N --light-depth D
python experiments/09_gating.py               --oof results/01_oof_seed42.csv
python experiments/10_cross_detector.py       --sample results/sampled_with_baselines.csv --relabel --benchmark BENCH
python experiments/11_iddaw_natural.py        --table TABLE --benchmark BENCH --iddaw IDDAW
python experiments/12_tau_soft_sensitivity.py --table TABLE
```

| ID | Result | Paper reference | Protocol |
|---|---|---|---|
| 01 | Main within-distribution performance, image-level bootstrap CI | Table `tab:main-results`, Abstract | GroupKFold(5) × seeds {42, 0, 1, 100, 2024}; bootstrap 300 resamples, seed 0 |
| 02 | BRISQUE / NIQE / BRISQUE+NIQE / Hybrid | Tables `tab:baselines`, `tab:per-condition-baselines` | 8,000-row subsample, seed-42 fold means |
| 03 | Leave-one-weather-out | Table `tab:loo` | RF seed 42 |
| 04 | Feature correlation | §VI, Correlation and Redundancy | Pearson on the full table |
| 05 | Ablation, redundancy, composite significance | Table `tab:ablation` | seed-42 folds; 25 paired runs on the subsample |
| 06 | Feature importance (MDI) | Table `tab:importance`, Fig. 4 | mean over seed-42 fold models |
| 07 | Threshold calibration | Table `tab:thresholds`, Fig. 5 | seed-42 OOF scores |
| 08 | CPU latency and downscaling fidelity | Table `tab:latency` | single thread, 720p frames |
| 09 | Risk gating and safe-mode escalation | Algorithm `alg:riskgate`, §VI | seed-42 OOF scores |
| 10 | YOLOv8n, Faster R-CNN, RT-DETR-l transfer | Table `tab:cross_arch` | absolute and quantile labels, Spearman |
| 11 | IDD-AW natural frames | §VI, IDD-AW check | frozen RF, sequence bootstrap 2,000 |
| 12 | τ_soft sensitivity | §IV-D | τ ∈ {0.20, 0.25, 0.30, 0.35, 0.40} |
