"""YOLOv8n wrapper for Stage 1 (Table `tab:detector-settings`)."""
from __future__ import annotations

import numpy as np

from .config import IMGSZ, NMS_IOU, SELECTION_MODEL
from .selection import Detection


class SelectionDetector:
    def __init__(self, weights: str = SELECTION_MODEL, device: str | None = None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.device = device

    def __call__(self, img_bgr: np.ndarray, conf: float) -> list[Detection]:
        r = self.model.predict(img_bgr, conf=conf, iou=NMS_IOU, imgsz=IMGSZ,
                               device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        ih, iw = r.orig_shape
        out = []
        for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(),
                                          r.boxes.conf.tolist(),
                                          r.boxes.cls.tolist()):
            out.append(Detection(cls=int(k), conf=float(c),
                                 cx=(x1 + x2) / 2 / iw, cy=(y1 + y2) / 2 / ih,
                                 w=(x2 - x1) / iw, h=(y2 - y1) / ih))
        return out
