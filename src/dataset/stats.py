"""Cell counts (Tables `tab:dataset-pass1`, `tab:dataset-final`) and class composition
(Table `tab:dataset-classes`)."""
from __future__ import annotations

import argparse
import csv
import glob
import os
from collections import Counter, defaultdict

from .config import CLASS_NAMES, CONDITIONS, ZONES


def cell_table(items) -> dict:
    t = {c: {z: 0 for z in ZONES} for c in CONDITIONS}
    for it in items:
        t[it["condition"]][it["zone"]] += 1
    return t


def print_cell_table(t: dict) -> None:
    print(f"{'Condition':<10}" + "".join(f"{z:>8}" for z in ZONES) + f"{'Total':>8}")
    col = Counter()
    for c in CONDITIONS:
        row = [t[c][z] for z in ZONES]
        col.update(dict(zip(ZONES, row)))
        print(f"{c:<10}" + "".join(f"{v:>8}" for v in row) + f"{sum(row):>8}")
    print(f"{'Total':<10}" + "".join(f"{col[z]:>8}" for z in ZONES) + f"{sum(col.values()):>8}")


def class_composition(items) -> dict:
    """Percentage of each class among the pseudo-label boxes of each condition."""
    counts = defaultdict(Counter)
    for it in items:
        for d in it["detections"]:
            counts[it["condition"]][d["cls"]] += 1
    return {c: {k: 100.0 * n / max(1, sum(counts[c].values())) for k, n in counts[c].items()}
            for c in CONDITIONS}


def print_class_composition(comp: dict) -> None:
    print(f"{'Class':<12}" + "".join(f"{c:>8}" for c in CONDITIONS))
    order = sorted(CLASS_NAMES, key=lambda k: -comp["Day"].get(k, 0.0))
    for k in order:
        print(f"{CLASS_NAMES[k]:<12}" + "".join(f"{comp[c].get(k, 0.0):>7.1f}%" for c in CONDITIONS))


def from_folder(root: str):
    """Recompute both tables from a built dataset folder (images + YOLO labels)."""
    items = []
    for c in CONDITIONS:
        for lbl in sorted(glob.glob(os.path.join(root, c, "labels", f"{c}_*_*.txt"))):
            zone = os.path.basename(lbl).split("_")[1]
            with open(lbl) as f:
                dets = [{"cls": int(line.split()[0])} for line in f if line.strip()]
            items.append({"condition": c, "zone": zone, "detections": dets})
    return items


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Tables of a built benchmark folder.")
    ap.add_argument("root")
    items = from_folder(ap.parse_args().root)
    print_cell_table(cell_table(items))
    print()
    print_class_composition(class_composition(items))
