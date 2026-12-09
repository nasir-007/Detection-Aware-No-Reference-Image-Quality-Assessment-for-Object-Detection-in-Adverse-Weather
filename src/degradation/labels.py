"""Detection-outcome label (paper Section IV-D, Eq. outcome)."""
from __future__ import annotations

TAU_SOFT = 0.30
CONSECUTIVE_FAIL_STOP = 10


def outcome(n_boxes: int, conf_max: float, tau_soft: float = TAU_SOFT) -> str:
    """hard: no box survives; soft: max confidence < tau_soft; otherwise none (success)."""
    if n_boxes == 0:
        return "hard"
    if conf_max < tau_soft:
        return "soft"
    return "none"


def failure_label(outcome_: str) -> int:
    """y(d) = 1[outcome(d) != success]."""
    return int(outcome_ != "none")
