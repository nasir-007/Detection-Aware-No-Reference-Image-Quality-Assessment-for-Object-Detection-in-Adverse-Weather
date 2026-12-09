"""Build the multi-weather benchmark (paper Section III).

Pipeline
--------
Stage 1  Object-aware selection
  for every image of every source:
      read image; reject if it fails the quality filter            (III-C2)
      condition <- source label, or brightness rule for BDD100K    (III-C3)
      PASS 1: YOLOv8n @ conf 0.50, IoU 0.7, imgsz 640
      keep target-class, centred, in-zone detections; the highest
      score (Eq. score) fixes the image's single (condition, zone) cell
  under-populated cells <- cells with < 125 pass-1 candidates
  PASS 2: YOLOv8n @ conf 0.20 on images without a pass-1 candidate;
          keep only those that resolve to an under-populated cell
Stage 2  Deduplication + cutoff
  global MD5 + 256-bit perceptual hash (Hamming <= 8) across ALL conditions;
  each cell is filled in descending score order up to 125 images,
  skipping any image that duplicates an already-accepted one.
Output
  {out}/{Condition}/images/{Condition}_{Zone}_{Index:03d}.jpg
  {out}/{Condition}/labels/{same}.txt       YOLO pseudo-labels (qualifying detections)
  {out}/candidates.jsonl                    every Stage-1 candidate
  {out}/manifest.csv                        source attribution of each kept image
  {out}/dedup_log.csv                       every rejected duplicate

Usage
  python -m src.dataset.build --config configs/dataset_sources.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from dataclasses import asdict

import cv2
from tqdm import tqdm

from .config import (CONDITIONS, CONF_PASS1, CONF_PASS2, JPEG_QUALITY, TARGET_PER_CELL, ZONES)
from .dedup import Deduplicator, md5_of_file, perceptual_hash
from .detector import SelectionDetector
from .quality import classify_day_night, passes_quality
from .selection import Detection, resolve_cell
from .sources import AUTO_DAYNIGHT, list_images, load_config
from .stats import cell_table, print_cell_table


def _candidate(path, source, condition, zone, sc, dets, pass_no):
    return {"path": path, "source": source, "condition": condition, "zone": zone,
            "score": sc, "pass": pass_no, "detections": [asdict(d) for d in dets]}


def stage1(sources, detector):
    candidates, rejected_pass1 = [], []
    stats = defaultdict(int)
    seen_paths = set()

    for src in sources:
        for path in tqdm(list_images(src), desc=f"pass1 {src.name}/{src.condition}"):
            real = os.path.realpath(path)
            if real in seen_paths:
                continue
            seen_paths.add(real)
            img = cv2.imread(path)
            if img is None:
                stats["unreadable"] += 1
                continue
            if not passes_quality(img):
                stats["quality_fail"] += 1
                continue
            cond = classify_day_night(img) if src.condition == AUTO_DAYNIGHT else src.condition
            if src.verify_daynight and classify_day_night(img) != cond:
                stats["daynight_mismatch"] += 1
                continue
            zone, sc, dets = resolve_cell(detector(img, CONF_PASS1))
            if zone is None:
                rejected_pass1.append((path, src.name, cond))
                continue
            candidates.append(_candidate(path, src.name, cond, zone, sc, dets, 1))

    pass1 = cell_table(candidates)
    print("\nStage 1, pass 1 (conf 0.50) candidates per cell:")
    print_cell_table(pass1)

    under = {(c, z) for c in CONDITIONS for z in ZONES if pass1[c][z] < TARGET_PER_CELL}
    print(f"\nUnder-populated cells (<{TARGET_PER_CELL}): {sorted(under)}")

    if under:
        for path, src_name, cond in tqdm(rejected_pass1, desc="pass2 (conf 0.20)"):
            img = cv2.imread(path)
            zone, sc, dets = resolve_cell(detector(img, CONF_PASS2))
            if zone is not None and (cond, zone) in under:
                candidates.append(_candidate(path, src_name, cond, zone, sc, dets, 2))

    print(f"\nStage 1 stats: {dict(stats)}; pooled candidates: {len(candidates)}")
    return candidates, pass1


def stage2(candidates, out_dir):
    dedup = Deduplicator()
    by_cell = defaultdict(list)
    for c in candidates:
        by_cell[(c["condition"], c["zone"])].append(c)

    kept, dup_log = [], []
    for cond in CONDITIONS:
        img_dir = os.path.join(out_dir, cond, "images")
        lbl_dir = os.path.join(out_dir, cond, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        for zone in ZONES:
            ranked = sorted(by_cell[(cond, zone)], key=lambda c: (-c["score"], c["path"]))
            n = 0
            for c in ranked:
                if n == TARGET_PER_CELL:
                    break
                img = cv2.imread(c["path"])
                md5, ph = md5_of_file(c["path"]), perceptual_hash(img)
                why = dedup.is_duplicate(md5, ph)
                if why:
                    dedup.rejected[why] += 1
                    dup_log.append({"path": c["path"], "condition": cond, "zone": zone, "reason": why})
                    continue
                dedup.accept(md5, ph)
                n += 1
                stem = f"{cond}_{zone}_{n:03d}"
                cv2.imwrite(os.path.join(img_dir, stem + ".jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
                    for d in map(lambda x: Detection(**x), c["detections"]):
                        f.write(f"{d.cls} {d.cx:.6f} {d.cy:.6f} {d.w:.6f} {d.h:.6f}\n")
                kept.append({**{k: c[k] for k in ("source", "condition", "zone", "score", "pass", "path")},
                             "file": stem + ".jpg", "md5": md5, "phash": f"{ph:064x}",
                             "detections": c["detections"]})
    print(f"\nStage 2 duplicates rejected: {dedup.rejected}")
    return kept, dup_log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/dataset_sources.yaml")
    ap.add_argument("--out", default=None, help="override output_dir from the config")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    sources, out_dir = load_config(args.config)
    out_dir = args.out or out_dir
    os.makedirs(out_dir, exist_ok=True)

    candidates, pass1 = stage1(sources, SelectionDetector(device=args.device))
    with open(os.path.join(out_dir, "candidates.jsonl"), "w") as f:
        for c in candidates:
            f.write(json.dumps(c) + "\n")

    kept, dup_log = stage2(candidates, out_dir)

    fields = ["file", "condition", "zone", "source", "pass", "score", "md5", "phash", "path"]
    with open(os.path.join(out_dir, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)
    with open(os.path.join(out_dir, "dedup_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "condition", "zone", "reason"])
        w.writeheader()
        w.writerows(dup_log)

    print("\nFinal dataset (Table `tab:dataset-final`):")
    print_cell_table(cell_table(kept))
    from .stats import class_composition, print_class_composition
    print("\nClass composition (Table `tab:dataset-classes`):")
    print_class_composition(class_composition(kept))


if __name__ == "__main__":
    main()
