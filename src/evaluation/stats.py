"""Paired tests across matched CV runs (paper Section V-E, Statistical Significance)."""
from __future__ import annotations

import numpy as np
from scipy.stats import ttest_rel, wilcoxon


def paired(a, b) -> dict[str, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return {"mean_a": a.mean(), "mean_b": b.mean(), "delta": (a - b).mean(),
            "t_p": float(ttest_rel(a, b).pvalue), "wilcoxon_p": float(wilcoxon(a, b).pvalue),
            "n": len(a)}
