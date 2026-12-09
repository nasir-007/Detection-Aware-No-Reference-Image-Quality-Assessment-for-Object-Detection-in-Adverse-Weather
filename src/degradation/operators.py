"""Condition-specific degradation operators (paper Section IV-C, Fig. degradation).

Day   -> rain streaks (controlled clean-to-degraded trajectory)
Night -> brightness reduction + Gaussian noise + headlight glow
Rain  -> additional rain streaks
Fog   -> depth-weighted fog + contrast reduction + Gaussian blur
"""
from __future__ import annotations

import math
import zlib

import cv2
import numpy as np


def apply_rain(img: np.ndarray, level: float) -> np.ndarray:
    """floor(600*level) random-angled streaks + whole-image scatter proportional to level."""
    rng = np.random.RandomState(int(level * 100) % 9999)
    out = img.astype(np.float32).copy()
    h, w = img.shape[:2]
    drop = 1.0 + level * 3.0
    for _ in range(int(level * 600)):
        x1, y1 = rng.randint(0, w), rng.randint(0, h)
        ang = rng.uniform(-15, -5)
        ln = rng.uniform(drop * 8, drop * 20)
        x2 = max(0, min(w - 1, int(x1 + ln * math.sin(math.radians(ang)))))
        y2 = max(0, min(h - 1, int(y1 + ln * math.cos(math.radians(ang)))))
        b = rng.uniform(160, 255)
        cv2.line(out, (x1, y1), (x2, y2), (b, b, b), max(1, int(drop * 0.6)), cv2.LINE_AA)
    out = out * (1 - level * 0.10) + level * 20
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_fog(img: np.ndarray, level: float) -> np.ndarray:
    """Depth-weighted fog (more at the top), near-white colour, blur kernel growing with level."""
    out = img.astype(np.float32).copy()
    h, w = img.shape[:2]
    fog = np.repeat(((1.0 - np.arange(h) / h) * level)[:, None], w, axis=1).astype(np.float32)
    fog3 = np.stack([fog] * 3, axis=2)
    out = out * (1 - fog3) + np.float32(220) * fog3 + level * 20
    if level > 0.1:
        k = max(1, int(level * 3)) * 2 + 1
        out = cv2.GaussianBlur(out.astype(np.uint8), (k, k), level * 3).astype(np.float32)
    m = out.mean()
    out = m + (1.0 - level * 0.35) * (out - m)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_night(img: np.ndarray, level: float, rng: np.random.RandomState | None = None) -> np.ndarray:
    """Subtract 60*level, add N(0, 25*level) noise, headlights for level > 0.3."""
    rng = rng or np.random.RandomState()
    out = img.astype(np.float32) - level * 60
    h, w = img.shape[:2]
    if level > 0.05:
        out = out + rng.normal(0, level * 25, out.shape)
    if level > 0.3:
        yy, xx = np.ogrid[:h, :w]
        cy, r = int(h * 0.55), w * 0.12 * level
        glow = sum(np.exp(-(((xx - int(w * fx)) ** 2 + (yy - cy) ** 2)) / (2 * r ** 2))
                   for fx in (0.35, 0.45)) * 255 * level * 0.8
        out = out + glow[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def step_rng(image_name: str, step: int) -> np.random.RandomState:
    """Night-noise generator seeded by (image, step), so any row can be regenerated alone."""
    return np.random.RandomState(zlib.crc32(f"{image_name}:{step}".encode()))


def degrade(img: np.ndarray, condition: str, level: float,
            rng: np.random.RandomState | None = None) -> np.ndarray:
    if level == 0:
        return img.copy()
    if condition in ("Day", "Rain"):
        return apply_rain(img, level)
    if condition == "Night":
        return apply_night(img, level, rng)
    if condition == "Fog":
        return apply_fog(img, level)
    raise ValueError(condition)
