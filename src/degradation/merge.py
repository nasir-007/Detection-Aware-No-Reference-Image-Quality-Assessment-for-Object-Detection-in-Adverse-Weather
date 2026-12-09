"""Assemble the experimental dataset from the per-condition files of `run.py`.

--mode clean      (default) one copy of every (image, degradation step) row.
--mode published  reproduces the file analysed in the paper (442,431 rows, Table
                  `tab:dataset-rows`). In the original run, the per-condition checkpoints
                  were cumulative within each Kaggle session (session 1: Day, Night;
                  session 2: Rain, Fog), and all four checkpoints were concatenated:
                      ck_Day   = Day
                      ck_Night = Day + Night
                      ck_Rain  = Rain
                      ck_Fog   = Rain + Fog
                  The published file therefore holds the Day and Rain rows twice.

Usage
  python -m src.degradation.merge --rows outputs/degradation --mode clean
  python -m src.degradation.merge --rows outputs/degradation --mode published
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

CONDITIONS = ("Day", "Night", "Rain", "Fog")
KEY = ["image_name", "degradation_step"]


def load(rows_dir):
    return {c: pd.read_csv(os.path.join(rows_dir, f"rows_{c}.csv")) for c in CONDITIONS}


def clean(parts):
    df = pd.concat([parts[c] for c in CONDITIONS], ignore_index=True)
    assert not df.duplicated(KEY).any(), "duplicate (image, step) rows"
    return df


def published(parts):
    ck = {"Day": parts["Day"],
          "Night": pd.concat([parts["Day"], parts["Night"]]),
          "Rain": parts["Rain"],
          "Fog": pd.concat([parts["Rain"], parts["Fog"]])}
    return pd.concat([ck["Fog"], ck["Day"], ck["Night"], ck["Rain"]], ignore_index=True)


def report(df):
    g = df.groupby("weather_type")
    t = pd.DataFrame({"rows": g.size(), "failure_rate_%": (g.failure_flag.mean() * 100).round(1)})
    print(t.reindex(CONDITIONS).to_string())
    print(f"Total rows: {len(df):,} | failure rate: {df.failure_flag.mean() * 100:.1f}% | "
          f"images: {df.image_name.nunique()} | duplicated (image, step): {df.duplicated(KEY).sum():,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", default="outputs/degradation")
    ap.add_argument("--mode", choices=("clean", "published"), default="clean")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    parts = load(args.rows)
    df = clean(parts) if args.mode == "clean" else published(parts)
    out = args.out or os.path.join(args.rows, f"experiment_{args.mode}.csv")
    df.to_csv(out, index=False)
    print(f"[{args.mode}] -> {out}")
    report(df)


if __name__ == "__main__":
    main()
