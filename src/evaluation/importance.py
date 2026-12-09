"""Random-Forest mean-decrease-in-impurity importance (paper Section VI, Feature Importance).

Importances are averaged over the five seed-42 GroupKFold fold models (MinMax on the training
fold), then renormalised to sum to one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.models import make_rf

from .cv import folds
from .data import LABEL


def mdi_importance(df: pd.DataFrame, features, seed: int = 42) -> pd.DataFrame:
    X, y = df[list(features)].values, df[LABEL].values
    imp = []
    for _, tr, _ in folds(df):
        sc = MinMaxScaler().fit(X[tr])
        imp.append(make_rf(seed).fit(sc.transform(X[tr]), y[tr]).feature_importances_)
    v = np.mean(imp, axis=0)
    t = pd.DataFrame({"feature": list(features), "importance": v / v.sum()})
    t = t.sort_values("importance", ascending=False, ignore_index=True)
    t["cumulative"] = t.importance.cumsum()
    return t


def top_k(importance: pd.DataFrame, k: int) -> list[str]:
    return importance.feature.head(k).tolist()
