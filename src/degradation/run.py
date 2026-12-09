"""Progressive degradation experiment (paper Sections IV-C, IV-D, V-A).

For every benchmark image of one condition:
    for d = 0, 1, ..., D_max (= 3000):
        level = d * 0.01
        I_d   = degrade(I_0, condition, level)          (I_0 at d = 0)
        x     = 11 base NR features of I_d
        det   = YOLOv11n(I_d), conf 0.20, NMS IoU 0.7, imgsz 640
        y     = 1 if no box or max conf < 0.30
        stop after 10 consecutive failures
Each condition is written to its own file: {out}/rows_{Condition}.csv

Usage
  python -m src.degradation.run --benchmark /path/Master_Dataset --out outputs/degradation
  python -m src.degradation.run ... --conditions Day Night
"""
from __future__ import annotations

import argparse
import glob
import os
import time
import zlib

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.features import compute_base_features
from .labels import CONSECUTIVE_FAIL_STOP, failure_label, outcome
from .operators import degrade

CONDITIONS = ("Day", "Night", "Rain", "Fog")
ZONES = ("Close", "Mid", "Long", "Far")
STEP_SIZE = 0.01
MAX_STEPS = 3000
DETECTOR = "yolo11n.pt"
CONF = 0.20
NMS_IOU = 0.7
IMGSZ = 640


class FailureDetector:
    def __init__(self, weights=DETECTOR, device=None):
        from ultralytics import YOLO
        self.model, self.device = YOLO(weights), device

    def __call__(self, img):
        r = self.model.predict(img, conf=CONF, iou=NMS_IOU, imgsz=IMGSZ,
                               device=self.device, verbose=False)[0]
        if len(r.boxes) == 0:
            return {"object_detected": "no", "confidence_max": 0.0, "confidence_avg": 0.0,
                    "bbox_count": 0, "detected_classes": ""}
        confs = r.boxes.conf.tolist()
        names = sorted({self.model.names[int(k)] for k in r.boxes.cls.tolist()})
        return {"object_detected": "yes", "confidence_max": round(max(confs), 4),
                "confidence_avg": round(float(np.mean(confs)), 4),
                "bbox_count": len(confs), "detected_classes": ",".join(names)}


def run_image(path, condition, detector):
    name = os.path.basename(path)
    zone = next((z for z in ZONES if f"_{z}_" in name), "Unknown")
    clean = cv2.imread(path)
    if clean is None:
        return []
    rng = np.random.RandomState(zlib.crc32(name.encode()))   # reproducible night noise
    rows, consec, first_fail, cont_start = [], 0, -1, -1
    for step in range(MAX_STEPS + 1):
        t0 = time.time()
        level = round(step * STEP_SIZE, 4)
        img = degrade(clean, condition, level, rng)
        feats = compute_base_features(img)
        det = detector(img)
        fail_t = outcome(det["bbox_count"], det["confidence_max"])
        y = failure_label(fail_t)
        if y:
            consec += 1
            first_fail = step if first_fail == -1 else first_fail
            if consec == CONSECUTIVE_FAIL_STOP:
                cont_start = step - CONSECUTIVE_FAIL_STOP + 1
        else:
            consec = 0
        zone_label = ("failure" if consec >= CONSECUTIVE_FAIL_STOP
                      else "degrading" if consec > 0 else "stable")
        rows.append({"image_name": name, "weather_type": condition, "distance_zone": zone,
                     "degradation_step": step, "degradation_level": level, **feats, **det,
                     "failure_flag": y, "failure_type": fail_t, "consec_fail_count": consec,
                     "first_fail_step": first_fail, "cont_fail_start": cont_start,
                     "zone_label": zone_label, "processing_time": round(time.time() - t0, 4)})
        if consec >= CONSECUTIVE_FAIL_STOP:
            break
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--out", default="outputs/degradation")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    detector = FailureDetector(device=args.device)
    for cond in args.conditions:
        imgs = sorted(glob.glob(os.path.join(args.benchmark, cond, "images", "*.jpg")))
        rows = []                                   # fresh list per condition
        for p in tqdm(imgs, desc=cond):
            rows += run_image(p, cond, detector)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.out, f"rows_{cond}.csv"), index=False)
        print(f"{cond}: {len(imgs)} images, {len(df):,} rows")


if __name__ == "__main__":
    main()
