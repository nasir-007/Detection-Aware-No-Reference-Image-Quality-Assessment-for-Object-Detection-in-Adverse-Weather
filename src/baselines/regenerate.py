"""Re-create the degraded frame behind any row of the experimental table."""
from __future__ import annotations

import os

import cv2

from src.degradation.operators import degrade, step_rng


def degraded_frame(benchmark: str, row):
    img = cv2.imread(os.path.join(benchmark, row["weather_type"], "images", row["image_name"]))
    if img is None:
        return None
    step = int(row["degradation_step"])
    return degrade(img, row["weather_type"], float(row["degradation_level"]),
                   step_rng(row["image_name"], step))
