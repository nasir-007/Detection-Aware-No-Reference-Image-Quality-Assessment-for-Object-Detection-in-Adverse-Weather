"""Perceptual NR-IQA baselines (Tables tab:baselines and tab:per-condition-baselines).

Input: the 8,000-row stratified subsample with BRISQUE/NIQE columns from
`python -m src.baselines.iqa`. Image-level GroupKFold(5); seed 42 is the reported setting
(fold means), all five seeds are printed as a supplement. Methods:
  Proposed-16 (RF), Hybrid-18 (RF: 16 + BRISQUE + NIQE), BRISQUE+NIQE (RF, 2 features),
  BRISQUE raw score, NIQE raw score (higher = worse = higher risk).
Per-condition AUC is computed inside each test fold from that fold's own rows.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler

from common import parser, save

from src.evaluation.cv import SEEDS, folds, per_condition_auc
from src.evaluation.data import COND, CONDITIONS, FEATURES, LABEL
from src.models import make_rf

MODELS = {"Proposed-16 (RF)": FEATURES,
          "Hybrid-18 (RF)": FEATURES + ["brisque", "niqe"],
          "BRISQUE+NIQE (RF)": ["brisque", "niqe"]}
RAW = {"BRISQUE (raw score)": "brisque", "NIQE (raw score)": "niqe"}


def evaluate(S, seed):
    y, cond = S[LABEL].values, S[COND].values
    rows = []
    for k, tr, te in folds(S):
        scores = {m: S[c].values[te] for m, c in RAW.items()}
        for m, feats in MODELS.items():
            X = S[feats].values
            sc = MinMaxScaler().fit(X[tr])
            scores[m] = make_rf(seed).fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
        for m, p in scores.items():
            rows.append({"seed": seed, "fold": k + 1, "method": m, "overall": roc_auc_score(y[te], p),
                         **per_condition_auc(y[te], p, cond[te])})
    return pd.DataFrame(rows)


def main():
    ap = parser(__doc__, table=False)
    ap.add_argument("--sample", required=True, help="sampled_with_baselines.csv")
    a = ap.parse_args()
    S = pd.read_csv(a.sample)
    from src.features import add_composite_features
    if not set(FEATURES) <= set(S.columns):
        S = add_composite_features(S)
    runs = pd.concat([evaluate(S, s) for s in SEEDS], ignore_index=True)
    save(runs, a.out, "02_baseline_runs.csv")
    cols = ["overall", *CONDITIONS]
    s42 = runs[runs.seed == 42].groupby("method")[cols]
    table = s42.mean().round(4).join(s42.std(ddof=1).round(4), rsuffix="_sd")
    table["gap_vs_proposed"] = (table["overall"] - table.loc["Proposed-16 (RF)", "overall"]).round(4)
    print("seed 42, mean (sd, ddof=1) over 5 folds:\n", table.to_string())
    print("\nall seeds x folds:\n", runs.groupby("method")[cols].mean().round(4).to_string())
    save(table, a.out, "02_baselines_seed42.csv")


if __name__ == "__main__":
    main()
