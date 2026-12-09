"""Stratified 8,000-row subsample used for every BRISQUE/NIQE comparison.

Rows are binned by weather x distance zone x decile of degradation level (deciles over the
whole table), and up to 50 rows are drawn per bin with random_state = 42
(4 x 4 x 10 x 50 = 8,000).
"""
from __future__ import annotations

import pandas as pd

N_PER_BIN = 50
SEED = 42


def stratified_sample(df: pd.DataFrame, n_per_bin: int = N_PER_BIN, seed: int = SEED) -> pd.DataFrame:
    d = df.copy()
    d["deg_decile"] = pd.qcut(d["degradation_level"], q=10, labels=False, duplicates="drop")
    return (d.groupby(["weather_type", "distance_zone", "deg_decile"], group_keys=False)
             .apply(lambda g: g.sample(min(len(g), n_per_bin), random_state=seed))
             .reset_index(drop=True))
