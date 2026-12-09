# src/dataset — Multi-Weather Benchmark (paper §III)

```bash
python -m src.dataset.build --config configs/dataset_sources.yaml   # build
python -m src.dataset.stats outputs/benchmark                       # recompute tables
python -m src.dataset.audit_daynight audit.csv                      # Day/Night rule vs manual labels
python -m src.dataset.provenance --benchmark /path/Master_Dataset   # validate the released benchmark
```

`provenance.py` validates the released 1,980-image benchmark against the paper. It matches each
image to its source image by perceptual hash and writes `attribution.csv`. It then checks that
each condition draws only from the sources listed in Section III-B, and it lists cross-condition
and within-cell near-duplicates in `near_duplicates.csv`.

The released 1,980-image benchmark is archived on Zenodo
(https://doi.org/10.5281/zenodo.21850194). Use that archive to reproduce the
experiments; this code documents and re-implements the selection procedure.

## Parameters (paper → code)

| Paper | Value | Code |
|---|---|---|
| §III-C, Table `tab:detector-settings` | YOLOv8n, imgsz 640, NMS IoU 0.7 | `config.py` |
| Pass 1 / Pass 2 confidence | 0.50 / 0.20 (pass 2 only for cells < 125) | `CONF_PASS1`, `CONF_PASS2`, `build.stage1` |
| Target classes | person, bicycle, car, motorcycle, bus, truck (0,1,2,3,5,7) | `TARGET_CLASSES` |
| Eq. (zone) | Close [0.05, 1.00], Mid [0.015, 0.05), Long [0.005, 0.015), Far [0.001, 0.005) | `selection.zone_of` |
| §III-C2 quality | ≥ 400×300; brightness ∈ (10, 248); std ≥ 5; Laplacian var ≥ 5 | `quality.passes_quality` |
| §III-C2 centredness | centre ∈ [0.10, 0.90]² | `selection.is_centered` |
| §III-C3 Day/Night | gray mean < 60 → Night (BDD100K only) | `quality.classify_day_night` |
| Eq. (score), Eq. (bonus) | a·c·(1+max(0, 1−2‖c−0.5‖)) | `selection.score` |
| Multi-zone images | best-scoring detection fixes the single cell | `selection.resolve_cell` |
| §III-D Stage 2 | MD5, then 16×16 mean-threshold 256-bit hash, Hamming ≤ 8 | `dedup.py` |
| Per-cell target | top 125 | `TARGET_PER_CELL` |
| §III-G naming | `{Condition}_{Zone}_{Index:03d}.jpg` | `build.stage2` |

## Pipeline
```
for image in sources:
    skip if quality filter fails
    condition = source label  |  brightness rule (BDD100K)
    pass 1: YOLOv8n conf 0.50 -> qualifying detections -> best score -> (condition, zone)
under = cells with < 125 pass-1 candidates
pass 2: images with no pass-1 candidate -> YOLOv8n conf 0.20 -> keep if cell in under
for cell in Condition x Zone:
    for candidate in sorted(cell, score desc):
        skip if MD5 or hash duplicate of ANY accepted image (all conditions)
        accept until 125
write images, YOLO pseudo-labels, manifest.csv, dedup_log.csv
```

## Implementation choices not fixed by the paper
- Deduplication is global across all four conditions, so one image cannot appear in two conditions.
- ACDC Night uses all splits including `*_ref`, as in the original run. Each image must also be classified Night by the brightness rule (`verify_daynight`), which rejects clear-day reference frames. ACDC Fog excludes `*_ref`.
- Files are processed in sorted order; no random shuffling.
- Output JPEG quality is 95 (taken from the original notebooks).
- The second auxiliary fog collection is not identified (`root: null` in the config).

The original notebooks contained manual curation steps between selection runs.
Running this code on the same sources is therefore not guaranteed to reproduce the
exact 1,980 images of the archived benchmark.
