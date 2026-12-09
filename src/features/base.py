"""Eleven no-reference base features (paper Section IV-A, Eqs. brightness-fftsnr)."""
from __future__ import annotations

import cv2
import numpy as np

EPS = 1e-6
BASE_FEATURES = ("brightness", "contrast", "sharpness", "blur_score", "noise_level", "snr",
                 "edge_density", "gradient", "entropy", "coherence", "fft_snr")
CANNY_LOW, CANNY_HIGH = 50, 150
MIN_COMPONENT_PX = 5


def fft_snr(gray: np.ndarray) -> float:
    """x11: 10 log10 of spectral magnitude inside a centred disc (radius min(h,w)/6) over outside."""
    mag = np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(np.float64))))
    h, w = gray.shape
    cy, cx, r = h // 2, w // 2, min(h, w) // 6
    yy, xx = np.ogrid[:h, :w]
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    return float(10 * np.log10(mag[disk].sum() / (mag[~disk].sum() + EPS)))


def compute_base_features(img_bgr: np.ndarray) -> dict[str, float]:
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gf = g.astype(np.float64)

    x1 = float(g.mean())                                            # brightness
    x2 = float(g.std())                                             # contrast
    x3 = float(cv2.Laplacian(g, cv2.CV_64F).var())                  # sharpness
    x4 = 1.0 / (x3 + EPS)                                           # blur score
    x5 = float(np.std(gf - cv2.GaussianBlur(g, (5, 5), 0).astype(np.float64)))  # noise
    x6 = x1 / (x5 + EPS)                                            # SNR

    edges = cv2.Canny(g, CANNY_LOW, CANNY_HIGH)
    x7 = float((edges > 0).sum()) / edges.size                      # edge density

    sx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    x8 = float(np.mean(np.sqrt(sx ** 2 + sy ** 2)))                 # gradient magnitude

    hist = cv2.calcHist([g], [0], None, [256], [0, 256])
    p = hist / (hist.sum() + EPS)
    x9 = float(-np.sum(p * np.log2(p + 1e-10)))                     # entropy

    e = (edges > 0).astype(np.uint8)                                # structural coherence
    n, _, stats, _ = cv2.connectedComponentsWithStats(e, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        x10 = float(areas[areas >= MIN_COMPONENT_PX].sum() / (e.sum() + EPS))
    else:
        x10 = 0.0

    x11 = fft_snr(g)                                                # FFT-SNR

    vals = (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11)
    # rounding as stored in the released experimental CSV
    digits = {"blur_score": 6}
    return {k: round(v, digits.get(k, 4)) for k, v in zip(BASE_FEATURES, vals)}
