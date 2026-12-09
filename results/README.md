# results/

Written by `scripts/run_pipeline.sh` into `results/<mode>/` (`published` or `clean`); large
files stay out of git. The experimental table itself (442,431 rows in the published mode) is
archived on Zenodo; see `data/README.md`.

| File | Script | Paper |
|---|---|---|
| `01_main_runs.csv`, `01_bootstrap_ci.json`, `01_oof_seed42.csv` | 01 | `tab:main-results` |
| `sampled_with_baselines.csv` | `src.baselines.iqa` | 8,000-row subsample |
| `02_baseline_runs.csv`, `02_baselines_seed42.csv` | 02 | `tab:baselines`, `tab:per-condition-baselines` |
| `03_lowo.csv` | 03 | `tab:loo` |
| `04_feature_correlation.csv` | 04 | correlation analysis |
| `05_ablation.csv`, `05_composites_significance.csv` | 05 | `tab:ablation` |
| `06_importance.csv` | 06 | `tab:importance` |
| `07_thresholds.json` | 07 | `tab:thresholds` |
| `08_latency.csv` | 08 | `tab:latency` |
| `09_gate.csv`, `09_escalation.csv` | 09 | gating |
| `10_sample_with_detector_labels.csv`, `10_cross_detector.csv` | 10 | `tab:cross_arch` |
| `11_frozen_rf.joblib`, `11_iddaw_frames.csv`, `11_iddaw_report.csv` | 11 | IDD-AW check |
| `12_tau_soft.csv` | 12 | τ_soft sweep |
| `figures/` | `figures/make_figures.py` | Figs. 2–5 |
