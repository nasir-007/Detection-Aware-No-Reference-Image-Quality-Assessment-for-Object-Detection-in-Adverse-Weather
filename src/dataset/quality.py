"""Image-level quality filter and Day/Night rule (Sections III-C2, III-C3)."""
from __future__ import annotations

import cv2
import numpy as np

from .config import (BRIGHTNESS_OPEN_RANGE, MIN_HEIGHT, MIN_LAPLACIAN_VAR, MIN_STD,
                     MIN_WIDTH, NIGHT_BRIGHTNESS_THRESHOLD)


def passes_quality(img_bgr: np.ndarray) -> bool:
    """Min 400x300 px; mean gray in (10, 248); std >= 5; Laplacian variance >= 5."""
    h, w = img_bgr.shape[:2]
    if w < MIN_WIDTH or h < MIN_HEIGHT:
        return False
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lo, hi = BRIGHTNESS_OPEN_RANGE
    if not (lo < float(gray.mean()) < hi):
        return False
    if float(gray.std()) < MIN_STD:
        return False
    if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < MIN_LAPLACIAN_VAR:
        return False
    return True


def mean_brightness(img_bgr: np.ndarray) -> float:
    return float(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).mean())


def classify_day_night(img_bgr: np.ndarray) -> str:
    """Grayscale mean below 60 -> Night, otherwise Day."""
    return "Night" if mean_brightness(img_bgr) < NIGHT_BRIGHTNESS_THRESHOLD else "Day"
