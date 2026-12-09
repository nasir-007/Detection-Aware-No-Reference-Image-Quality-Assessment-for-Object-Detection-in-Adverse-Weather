# Original-run outputs that match the paper

Each PNG is rendered from the **saved output** of a cell in the original Kaggle notebooks
(the code panel is abbreviated; output lines are verbatim, a contiguous excerpt). Nothing here
was recomputed.

| File | Notebook / cell | Paper |
|---|---|---|
| `01_main_results_25runs.png` | `testforq1.ipynb` cell 3 | `tab:main-results` (25-run view) |
| `01_bootstrap_ci.png` | `testforq1 (5).ipynb` cell 23 | CI [0.886, 0.894] |
| `02_baselines_table7_seed42.png` | `testforq1 (5).ipynb` cell 21 | `tab:baselines`, `tab:per-condition-baselines` |
| `03_lowo_06_thresholds.png` | `testforq1.ipynb` cell 5 | `tab:loo`, `tab:thresholds` |
| `08_cross_version_yolov8n.png` | `testforq1 (5).ipynb` cell 13 | `tab:cross_arch` (YOLOv8n, absolute) |
| `08_cross_detector_master.png` | `testforq1 (5).ipynb` cell 25 | `tab:cross_arch` (κ, base rates) |
| `08_cross_detector_quantile_E4d.png` | `testforq1 (5).ipynb` cell 27 | `tab:cross_arch` (quantile labels) |
| `09_iddaw_natural.png` | `testforq1 (4).ipynb` cell 8 | IDD-AW check |
| `10_tau_soft_sensitivity.png` | `testforq1 (5).ipynb` cell 9 | §IV-D τ_soft sweep |

Notes
* `01_main_results_25runs.png` shows AUC 0.8909 ± 0.0046 and AP 0.6121 ± 0.0101 (25 runs,
  ddof 1). The paper's ± 0.0045 / 0.6122 ± 0.0106 is the seed-42, 5-fold view (ddof 0), visible
  in `10_tau_soft_sensitivity.png` at τ = 0.30.
* All runs used the 442,431-row published table (see `src/degradation/README.md`).
