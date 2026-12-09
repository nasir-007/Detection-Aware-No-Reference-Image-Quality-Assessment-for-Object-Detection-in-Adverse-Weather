"""Zone assignment, centeredness, and per-zone selection score (Sections III-C1, III-C2, III-C4)."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import CENTER_RANGE, TARGET_CLASSES, ZONE_BOUNDS


@dataclass
class Detection:
    cls: int
    conf: float
    cx: float   # normalized centre x
    cy: float   # normalized centre y
    w: float    # normalized width
    h: float    # normalized height

    @property
    def area(self) -> float:
        return self.w * self.h


def zone_of(a: float) -> str | None:
    """Eq. (zone)."""
    if 0.05 <= a <= 1.00:
        return "Close"
    if 0.015 <= a < 0.05:
        return "Mid"
    if 0.005 <= a < 0.015:
        return "Long"
    if 0.001 <= a < 0.005:
        return "Far"
    return None


assert set(ZONE_BOUNDS) == {"Close", "Mid", "Long", "Far"}


def is_centered(d: Detection) -> bool:
    lo, hi = CENTER_RANGE
    return lo <= d.cx <= hi and lo <= d.cy <= hi


def bonus(cx: float, cy: float) -> float:
    """Eq. (bonus): max(0, 1 - 2*sqrt((cx-0.5)^2 + (cy-0.5)^2))."""
    return max(0.0, 1.0 - 2.0 * math.sqrt((cx - 0.5) ** 2 + (cy - 0.5) ** 2))


def score(d: Detection) -> float:
    """Eq. (score): a * c * (1 + bonus)."""
    return d.area * d.conf * (1.0 + bonus(d.cx, d.cy))


def qualifying(dets: list[Detection]) -> list[Detection]:
    """Target class, centred, and inside one of the four zones."""
    return [d for d in dets
            if d.cls in TARGET_CLASSES and is_centered(d) and zone_of(d.area) is not None]


def resolve_cell(dets: list[Detection]) -> tuple[str | None, float, list[Detection]]:
    """Each qualifying detection is scored in its own zone; the highest-scoring one
    fixes the single zone of the image. Returns (zone, score, qualifying detections)."""
    q = qualifying(dets)
    if not q:
        return None, 0.0, []
    best = max(q, key=score)
    return zone_of(best.area), score(best), q
