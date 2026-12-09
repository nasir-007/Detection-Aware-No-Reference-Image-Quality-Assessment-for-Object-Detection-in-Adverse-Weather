#!/usr/bin/env bash
# End-to-end reproduction, in the order of the paper.
#   MODE=published (default) reproduces the 442,431-row table analysed in the paper;
#   MODE=clean uses one copy per (image, step) row (293,046 rows). See src/degradation/README.md.
# Optional: IDDAW=/path/to/IDDAW enables the natural-frame check; LIGHT_TREES / LIGHT_DEPTH enable 08_latency.
set -euo pipefail
MODE=${MODE:-published}
BENCH=${BENCH:-outputs/Master_Dataset}
ROWS=${ROWS:-outputs/degradation}
RES=${RES:-results/$MODE}
TABLE=$ROWS/experiment_$MODE.csv
SAMPLE=$RES/sampled_with_baselines.csv
X="python experiments"

# §III  benchmark (Stage 1 conf 0.50 -> 1,503; Stage 2 conf 0.20 -> 1,980)
python -m src.dataset.build --config configs/dataset_sources.yaml --out "$BENCH"
# §IV   progressive degradation + YOLOv11n labels, then merge
python -m src.degradation.run --benchmark "$BENCH" --out "$ROWS"
python -m src.degradation.merge --rows "$ROWS" --mode "$MODE"
# §V    8,000-row subsample with BRISQUE / NIQE
python -m src.baselines.iqa --table "$TABLE" --benchmark "$BENCH" --out "$SAMPLE"

# §VI   results
$X/01_main_results.py        --table "$TABLE" --out "$RES"
$X/02_baselines.py           --sample "$SAMPLE" --out "$RES"
$X/03_lowo.py                --table "$TABLE" --out "$RES"
$X/04_feature_correlation.py --table "$TABLE" --out "$RES"
$X/05_ablation.py            --table "$TABLE" --sample "$SAMPLE" --out "$RES"
$X/06_feature_importance.py  --table "$TABLE" --out "$RES"
$X/07_thresholds.py          --oof "$RES/01_oof_seed42.csv" --out "$RES"
if [[ -n "${LIGHT_TREES:-}" && -n "${LIGHT_DEPTH:-}" ]]; then
  $X/08_latency.py --table "$TABLE" --benchmark "$BENCH" --light-trees "$LIGHT_TREES" --light-depth "$LIGHT_DEPTH" --out "$RES"
fi
$X/09_gating.py              --oof "$RES/01_oof_seed42.csv" --out "$RES"
$X/10_cross_detector.py      --sample "$SAMPLE" --relabel --benchmark "$BENCH" --out "$RES"
if [[ -n "${IDDAW:-}" ]]; then
  $X/11_iddaw_natural.py --table "$TABLE" --benchmark "$BENCH" --iddaw "$IDDAW" --out "$RES"
fi
$X/12_tau_soft_sensitivity.py --table "$TABLE" --out "$RES"

# figures
python figures/make_figures.py --table "$TABLE" --results "$RES" --benchmark "$BENCH" --out "$RES/figures"
