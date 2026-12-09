# experiments/

One script per result reported in §VI. Run from the repository root; every script writes to
`--out` (default `results/`). `TABLE` is `experiment_published.csv` (442,431 rows, the file
analysed in the paper) or `experiment_clean.csv` (293,046 rows), both from
`python -m src.degradation.merge` (see `src/degradation/README.md`, *Known issue*).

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

## Status against the original Kaggle runs

Checked against the saved outputs of the original notebooks (`outputs/` holds renders of the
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
