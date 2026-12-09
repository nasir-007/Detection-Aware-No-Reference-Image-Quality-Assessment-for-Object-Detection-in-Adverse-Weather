# figures/

`make_figures.py` regenerates the data figures from the experimental table and the CSVs written
by `experiments/`. The versions printed in the paper are in `paper/latex/figures/`.

```bash
python figures/make_figures.py --table TABLE --results results/published --benchmark BENCH --out figures/out
```

| Paper figure | Paper file | Script output | Inputs |
|---|---|---|---|
| System architecture (Fig. 1) | `system_architecture_v2.png` | — (drawn by hand) | — |
| Degradation samples | `degradation_samples.png` | `fig_degradation_samples.png` | `--benchmark` |
| Fig. 2 confidence decay | `figure2_confidence_decay.png` | `fig2_confidence_decay.png` | table |
| Fig. 3 zone × weather | `figure3_zone_weather.png` | `fig3_zone_weather.png` | table, `01_oof_seed42.csv` |
| Fig. 4 consolidated summary | `figure4_consolidated.png` | `fig4_consolidated.png` | `01_main_runs.csv`, `03_lowo.csv`, `06_importance.csv` |
| Fig. 5 threshold calibration | `figure5_calibration.png` | `fig5_calibration.png` | `01_oof_seed42.csv` |

Figures 2 and 3 use one copy of every (image, step) row, so the doubled Day/Rain rows of the
published table do not change them. The layout follows the paper's captions; colours and
fonts are not pixel-identical to the published images.
