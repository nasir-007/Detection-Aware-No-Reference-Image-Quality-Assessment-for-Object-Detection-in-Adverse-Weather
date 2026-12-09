"""Leave-one-weather-out (paper Section V-F-2): train on three conditions, test on the fourth."""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler

from src.models import make_rf

from .data import COND, CONDITIONS, LABEL


def run_lowo(df: pd.DataFrame, features, seed: int = 42) -> pd.DataFrame:
    X, y, w = df[list(features)].values, df[LABEL].values, df[COND].values
    rows = []
    for held in CONDITIONS:
        tr, te = w != held, w == held
        sc = MinMaxScaler().fit(X[tr])
        p = make_rf(seed).fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
        rows.append({"held_out": held, "n_train_rows": int(tr.sum()), "n_test_rows": int(te.sum()),
                     "test_failure_rate": y[te].mean(),
                     "auc": roc_auc_score(y[te], p), "ap": average_precision_score(y[te], p)})
    return pd.DataFrame(rows)
