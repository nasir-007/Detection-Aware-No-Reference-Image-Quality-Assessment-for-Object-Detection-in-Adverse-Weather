"""Image-level GroupKFold (paper Section V-F-1).

GroupKFold(n_splits=5, groups=image_name): every degradation step of an image falls in the same
fold, so no image is seen in both training and test. The MinMax scaler is fitted on the training
fold only. The protocol is repeated for seeds {42, 0, 1, 100, 2024} (25 runs); the seed is the
classifier's random_state (GroupKFold itself is deterministic).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler

from src.models import make_rf

from .data import COND, CONDITIONS, GROUP, LABEL

SEEDS = (42, 0, 1, 100, 2024)
N_SPLITS = 5
# per-condition AUC is reported for a fold only when the condition has > 50 rows and > 5 failures
MIN_COND_ROWS, MIN_COND_POS = 50, 5


def per_condition_auc(y, score, cond) -> dict[str, float]:
    out = {}
    for c in CONDITIONS:
        m = cond == c
        ok = m.sum() > MIN_COND_ROWS and y[m].sum() > MIN_COND_POS and y[m].sum() < m.sum()
        out[c] = roc_auc_score(y[m], score[m]) if ok else np.nan
    return out


def folds(df: pd.DataFrame, n_splits: int = N_SPLITS):
    g = df[GROUP].values
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(df, df[LABEL], g)):
        assert not set(g[tr]) & set(g[te]), "image leakage between folds"
        yield k, tr, te


def run_groupkfold(df: pd.DataFrame, features, seed: int = 42,
                   make_model: Callable = make_rf, n_splits: int = N_SPLITS):
    """Return (per-fold metrics DataFrame, out-of-fold risk scores)."""
    X, y, cond = df[list(features)].values, df[LABEL].values, df[COND].values
    oof = np.full(len(df), np.nan)
    rows = []
    for k, tr, te in folds(df, n_splits):
        sc = MinMaxScaler().fit(X[tr])
        model = make_model(seed).fit(sc.transform(X[tr]), y[tr])
        Xte = sc.transform(X[te])
        p = model.predict_proba(Xte)[:, 1]
        oof[te] = p
        rows.append({"seed": seed, "fold": k + 1, "n_test_rows": len(te),
                     "n_test_images": df[GROUP].iloc[te].nunique(),
                     "auc": roc_auc_score(y[te], p), "ap": average_precision_score(y[te], p),
                     "f1": f1_score(y[te], model.predict(Xte)),
                     **{f"auc_{c}": v for c, v in per_condition_auc(y[te], p, cond[te]).items()}})
    return pd.DataFrame(rows), oof


def run_multiseed(df, features, seeds=SEEDS, make_model: Callable = make_rf):
    return pd.concat([run_groupkfold(df, features, s, make_model)[0] for s in seeds],
                     ignore_index=True)


def summarize(runs: pd.DataFrame, ddof: int = 1) -> pd.DataFrame:
    cols = [c for c in runs.columns if c.startswith(("auc", "ap", "f1"))]
    return pd.DataFrame({"mean": runs[cols].mean(), "std": runs[cols].std(ddof=ddof)})
