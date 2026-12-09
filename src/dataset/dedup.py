"""Two-tier deduplication (Section III-D): MD5 of raw bytes, then a 256-bit
perceptual hash (16x16, mean-thresholding) with Hamming distance <= 8."""
from __future__ import annotations

import hashlib

import cv2
import numpy as np

from .config import PHASH_MAX_HAMMING, PHASH_SIZE


def md5_of_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def perceptual_hash(img_bgr: np.ndarray, size: int = PHASH_SIZE) -> int:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size)).astype(np.float64)
    bits = (small > small.mean()).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class Deduplicator:
    """Keeps the hashes of accepted images; `accept` returns False for duplicates."""

    def __init__(self, max_hamming: int = PHASH_MAX_HAMMING):
        self.max_hamming = max_hamming
        self.md5s: set[str] = set()
        self.phashes: list[int] = []
        self.rejected = {"md5": 0, "phash": 0}

    def is_duplicate(self, md5: str, ph: int) -> str | None:
        if md5 in self.md5s:
            return "md5"
        if any(hamming(ph, p) <= self.max_hamming for p in self.phashes):
            return "phash"
        return None

    def accept(self, md5: str, ph: int) -> bool:
        why = self.is_duplicate(md5, ph)
        if why:
            self.rejected[why] += 1
            return False
        self.md5s.add(md5)
        self.phashes.append(ph)
        return True
