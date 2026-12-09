"""Independent detectors used to re-label the 8,000-row subsample (paper Table tab:cross_arch).

Each detector sees the same regenerated degraded frame. Detections below confidence 0.20 are
discarded (as for YOLOv11n), no class filter is applied, and a row is a failure when the
maximum remaining confidence is below tau_soft = 0.30 (0 when nothing is detected).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

CONF, TAU_SOFT = 0.20, 0.30


class UltralyticsDetector:
    def __init__(self, weights):                 # 'yolov8n.pt' or 'rtdetr-l.pt'
        from ultralytics import RTDETR, YOLO
        self.model = (RTDETR if "rtdetr" in weights else YOLO)(weights)

    def conf_max(self, img_bgr) -> float:
        b = self.model(img_bgr, conf=CONF, verbose=False)[0].boxes
        return float(b.conf.max()) if len(b) else 0.0


class FasterRCNN:
    def __init__(self, device=None):
        from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights,
                                                  fasterrcnn_resnet50_fpn_v2)
        w = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = fasterrcnn_resnet50_fpn_v2(weights=w).eval().to(self.device)
        self.pre = w.transforms()

    @torch.no_grad()
    def conf_max(self, img_bgr) -> float:
        from PIL import Image
        t = self.pre(Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))).to(self.device)
        s = self.model([t])[0]["scores"]
        s = s[s >= CONF]
        return float(s.max()) if len(s) else 0.0


DETECTORS = {"yolov8n": lambda: UltralyticsDetector("yolov8n.pt"),
             "frcnn": lambda: FasterRCNN(),
             "rtdetr": lambda: UltralyticsDetector("rtdetr-l.pt")}


def failure(conf_max) -> np.ndarray:
    return (np.asarray(conf_max) < TAU_SOFT).astype(int)


def quantile_label(conf_max, rate: float) -> np.ndarray:
    """Post-hoc scale-free label: the lowest-confidence rows, at the reference failure rate."""
    n = int(round(rate * len(conf_max)))
    ranks = np.argsort(np.argsort(np.asarray(conf_max), kind="stable"), kind="stable") + 1
    return (ranks <= n).astype(int)
