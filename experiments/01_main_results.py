"""Main within-distribution result (Table tab:main-results) and image-level bootstrap CI.

Protocol: 16 features, RF (200 / depth 8 / balanced), image-level GroupKFold(5), MinMax fitted on
the training fold, seeds {42, 0, 1, 100, 2024}. Prints two summaries:
  * 25 runs (5 seeds x 5 folds), std with ddof = 1;
  * seed 42 only, 5 folds, std with ddof = 0 (the convention of the tau_soft sweep).
The bootstrap CI resamples whole images (300 resamples, seed 0) on pooled seed-42 OOF scores.
"""
from common import parser, save

from src.evaluation.bootstrap import auc_ci
from src.evaluation.cv import SEEDS, run_groupkfold, summarize
from src.evaluation.data import FEATURES, GROUP, LABEL, describe, load_corpus
from sklearn.metrics import roc_auc_score
import pandas as pd


def main():
    a = parser(__doc__).parse_args()
    df = load_corpus(a.table)
    print(describe(df))
    runs, oof42 = [], None
    for s in SEEDS:
        r, oof = run_groupkfold(df, FEATURES, seed=s)
        runs.append(r)
        oof42 = oof if s == 42 else oof42
    runs = pd.concat(runs, ignore_index=True)
    save(runs, a.out, "01_main_runs.csv")
    print("\n25 runs (ddof=1):\n", summarize(runs).round(4).to_string())
    print("\nseed 42, 5 folds (ddof=0):\n", summarize(runs[runs.seed == 42], ddof=0).round(4).to_string())
    y = df[LABEL].values
    lo, hi = auc_ci(y, oof42, df[GROUP].values, n_boot=300, seed=0)
    ci = {"pooled_oof_auc_seed42": round(roc_auc_score(y, oof42), 4), "ci95_image_level": [round(lo, 4), round(hi, 4)]}
    print("\n", ci)
    save(ci, a.out, "01_bootstrap_ci.json")
    df.assign(oof_risk=oof42)[[GROUP, "weather_type", "degradation_step", LABEL, "oof_risk"]] \
      .to_csv(f"{a.out}/01_oof_seed42.csv", index=False)


if __name__ == "__main__":
    main()
