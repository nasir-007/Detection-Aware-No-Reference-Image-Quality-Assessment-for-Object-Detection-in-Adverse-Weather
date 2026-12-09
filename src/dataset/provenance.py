"""Validate the released benchmark against the paper's source and deduplication claims.

For every image of a built/released benchmark folder this script finds the source image
it was taken from (nearest 256-bit perceptual hash over all configured source datasets),
and then checks:

  1. Source attribution per condition vs Section III-B:
       Day   <- BDD100K
       Night <- BDD100K, ACDC
       Rain  <- Cityscapes-Rain, DAWN
       Fog   <- Foggy-Cityscapes, ACDC, DAWN, Aux-Fog
  2. Cross-condition near-duplicates inside the benchmark (Hamming <= 8, Section III-D).
  3. Within-cell near-duplicates inside the benchmark.

Usage
  python -m src.dataset.provenance --benchmark /path/Master_Dataset \
        --config configs/dataset_sources.yaml --out outputs/provenance
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
from collections import Counter, defaultdict

import cv2
import numpy as np
from tqdm import tqdm

from .config import CONDITIONS, PHASH_MAX_HAMMING, PHASH_SIZE
from .sources import list_images, load_config

EXPECTED_SOURCES = {
    "Day": {"BDD100K"},
    "Night": {"BDD100K", "ACDC"},
    "Rain": {"Cityscapes-Rain", "DAWN"},
    "Fog": {"Foggy-Cityscapes", "ACDC", "DAWN", "Aux-Fog-1", "Aux-Fog-2"},
}
WORDS = PHASH_SIZE * PHASH_SIZE // 64  # 256 bits -> 4 x uint64


def hash_words(path: str) -> np.ndarray | None:
    """Same 16x16 mean-threshold hash as `dedup.perceptual_hash`, packed into 4 uint64."""
    img = cv2.imread(path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (PHASH_SIZE, PHASH_SIZE)).astype(np.float64)
    bits = (small > small.mean()).flatten().astype(np.uint8)
    return np.packbits(bits).view(">u8").astype(np.uint64)


def hamming_matrix(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """q: (n, 4), ref: (m, 4) -> (n, m) Hamming distances."""
    return np.bitwise_count(q[:, None, :] ^ ref[None, :, :]).sum(-1)


def index_sources(sources, cache: str):
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        print(f"[cache] {cache}: {len(z['paths'])} source hashes")
        return z["hashes"], list(z["paths"]), list(z["names"])
    hashes, paths, names = [], [], []
    for src in sources:
        for p in tqdm(list_images(src), desc=f"hash {src.name}"):
            h = hash_words(p)
            if h is not None:
                hashes.append(h); paths.append(p); names.append(src.name)
    hashes = np.stack(hashes)
    np.savez(cache, hashes=hashes, paths=np.array(paths), names=np.array(names))
    return hashes, paths, names


def benchmark_images(root: str):
    items = []
    for c in CONDITIONS:
        for p in sorted(glob.glob(os.path.join(root, c, "images", f"{c}_*_*.jpg"))):
            items.append((p, c, os.path.basename(p).split("_")[1]))
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--config", default="configs/dataset_sources.yaml")
    ap.add_argument("--out", default="outputs/provenance")
    ap.add_argument("--max-hamming", type=int, default=PHASH_MAX_HAMMING)
    ap.add_argument("--chunk", type=int, default=64)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sources, _ = load_config(args.config)
    ref, ref_paths, ref_names = index_sources(sources, os.path.join(args.out, "source_hashes.npz"))

    items = benchmark_images(args.benchmark)
    if not items:
        raise SystemExit(f"No {{Condition}}/images/{{Condition}}_{{Zone}}_*.jpg files under {args.benchmark}")
    qh = np.stack([hash_words(p) for p, _, _ in tqdm(items, desc="hash benchmark")])

    # 1. source attribution
    rows, table = [], defaultdict(Counter)
    for i in tqdm(range(0, len(items), args.chunk), desc="match"):
        d = hamming_matrix(qh[i:i + args.chunk], ref)
        for j, row in enumerate(d):
            k = int(row.argmin()); dist = int(row[k])
            p, cond, zone = items[i + j]
            src = ref_names[k] if dist <= args.max_hamming else "UNMATCHED"
            table[cond][src] += 1
            rows.append({"file": os.path.basename(p), "condition": cond, "zone": zone,
                         "source": src, "hamming": dist, "source_path": ref_paths[k],
                         "expected": src in EXPECTED_SOURCES[cond]})
    with open(os.path.join(args.out, "attribution.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    print("\n1) Source attribution per condition")
    for c in CONDITIONS:
        bad = {s: n for s, n in table[c].items() if s not in EXPECTED_SOURCES[c]}
        print(f"  {c:<6} {dict(table[c])}")
        print(f"         not allowed by Section III-B: {bad if bad else 'none'}")

    # 2-3. near-duplicates inside the benchmark
    d = hamming_matrix(qh, qh)
    iu = np.triu_indices(len(items), 1)
    close = d[iu] <= args.max_hamming
    pairs = [(items[a], items[b], int(d[a, b])) for a, b in zip(iu[0][close], iu[1][close])]
    cross = [x for x in pairs if x[0][1] != x[1][1]]
    within = [x for x in pairs if x[0][1] == x[1][1]]
    with open(os.path.join(args.out, "near_duplicates.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_a", "condition_a", "file_b", "condition_b", "hamming"])
        for a, b, h in pairs:
            w.writerow([os.path.basename(a[0]), a[1], os.path.basename(b[0]), b[1], h])
    print(f"\n2) Cross-condition near-duplicate pairs (<= {args.max_hamming}): {len(cross)}")
    print(f"   by condition pair: {dict(Counter(tuple(sorted((a[1], b[1]))) for a, b, _ in cross))}")
    print(f"3) Same-condition near-duplicate pairs: {len(within)}")
    print(f"\nCSV files written to {args.out}")


if __name__ == "__main__":
    main()
