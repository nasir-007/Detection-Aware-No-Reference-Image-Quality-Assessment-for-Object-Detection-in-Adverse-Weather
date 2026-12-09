"""Load the experimental table produced by `src.degradation.merge`.

The table carries one row per (image, degradation step) with the 11 base features; the five
composites are added here. `--mode published` files hold 442,431 rows (Day and Rain rows twice,
see src/degradation/README.md, "Known issue"); `--mode clean` files hold one copy per row.
"""
from __future__ import annotations

import pandas as pd

from src.features import ALL_FEATURES, BASE_FEATURES, add_composite_features

CONDITIONS = ("Day", "Night", "Rain", "Fog")
ZONES = ("Close", "Mid", "Long", "Far")
LABEL, GROUP, COND = "failure_flag", "image_name", "weather_type"
FEATURES = list(ALL_FEATURES)


def load_corpus(path: str) -> pd.DataFrame:
    df = pd.read_pickle(path) if path.endswith(".pkl") else pd.read_csv(path)
    if not set(ALL_FEATURES) <= set(df.columns):
        df = add_composite_features(df)
    df = df.dropna(subset=list(BASE_FEATURES) + [LABEL]).reset_index(drop=True)
    df[LABEL] = df[LABEL].astype(int)
    return df


def describe(df: pd.DataFrame) -> str:
    return (f"{len(df):,} rows | {df[GROUP].nunique():,} images | "
            f"failure rate {100 * df[LABEL].mean():.2f}%")
