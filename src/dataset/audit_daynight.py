"""Agreement of the Day/Night brightness rule with manual labels (Section III-C3).

Input: CSV with columns `path,label` (label in {Day, Night}), e.g. a 1,000-image audit set.
Usage: python -m src.dataset.audit_daynight audit.csv
"""
from __future__ import annotations

import argparse
import csv

import cv2

from .quality import classify_day_night


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    rows = list(csv.DictReader(open(ap.parse_args().csv)))
    agree = n = 0
    confusion = {(a, b): 0 for a in ("Day", "Night") for b in ("Day", "Night")}
    for r in rows:
        img = cv2.imread(r["path"])
        if img is None:
            continue
        pred = classify_day_night(img)
        confusion[(r["label"], pred)] += 1
        agree += pred == r["label"]
        n += 1
    print(f"Images: {n}  Agreement: {agree / max(1, n):.4f}")
    for (t, p), v in confusion.items():
        print(f"  manual={t:<5} rule={p:<5} {v}")


if __name__ == "__main__":
    main()
