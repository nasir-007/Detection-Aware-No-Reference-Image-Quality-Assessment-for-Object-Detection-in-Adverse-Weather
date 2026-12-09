"""Shared CLI plumbing for the experiment scripts (run from the repository root)."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parser(doc: str, table: bool = True) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    if table:
        ap.add_argument("--table", required=True,
                        help="experiment_{published,clean}.csv from src.degradation.merge")
    ap.add_argument("--out", default="results")
    return ap


def save(obj, out_dir: str, name: str):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    if hasattr(obj, "to_csv"):
        import pandas as pd
        obj.to_csv(path, index=not isinstance(obj.index, pd.RangeIndex))
    else:
        with open(path, "w") as f:
            json.dump(obj, f, indent=2)
    print("saved", path)
