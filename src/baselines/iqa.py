"""BRISQUE and NIQE through the pyiqa reference implementations.

Both are lower-is-better quality scores, so the raw score is used directly as a failure-risk
score (higher score = worse image = higher risk).

Usage
  python -m src.baselines.iqa --table experiment_published.csv --benchmark Master_Dataset \
         --out results/sampled_with_baselines.csv
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import torch
from tqdm import tqdm

from src.evaluation.data import load_corpus

from .regenerate import degraded_frame
from .sampling import stratified_sample


class PerceptualIQA:
    def __init__(self, device=None):
        import pyiqa
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.brisque = pyiqa.create_metric("brisque", device=self.device)
        self.niqe = pyiqa.create_metric("niqe", device=self.device)

    @torch.no_grad()
    def __call__(self, img_bgr):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div(255).to(self.device)
        return float(self.brisque(t).cpu()), float(self.niqe(t).cpu())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--out", default="results/sampled_with_baselines.csv")
    a = ap.parse_args()
    s = stratified_sample(load_corpus(a.table))
    iqa = PerceptualIQA()
    b, n = [], []
    for _, r in tqdm(s.iterrows(), total=len(s)):
        img = degraded_frame(a.benchmark, r)
        bb, nn = iqa(img) if img is not None else (np.nan, np.nan)
        b.append(bb); n.append(nn)
    s["brisque"], s["niqe"] = b, n
    s = s.dropna(subset=["brisque", "niqe"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    s.to_csv(a.out, index=False)
    print(f"{len(s):,} rows -> {a.out}")


if __name__ == "__main__":
    main()
