"""Image-level non-parametric bootstrap (paper Section V-E): whole images are resampled, keeping
all degradation steps of an image together."""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import roc_auc_score


def image_bootstrap(fn: Callable[[np.ndarray], float], groups, n_boot: int = 300, seed: int = 0,
                    min_ok: float = 0.9):
    """95% percentile interval of fn(row_indices) over resampled images."""
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        ii = np.concatenate([idx[k] for k in rng.integers(0, len(uniq), len(uniq))])
        try:
            vals.append(fn(ii))
        except ValueError:          # a resample with one class only
            pass
    if len(vals) < min_ok * n_boot:
        return np.nan, np.nan
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def auc_ci(y, score, groups, n_boot: int = 300, seed: int = 0):
    y, score = np.asarray(y), np.asarray(score)
    return image_bootstrap(lambda ii: roc_auc_score(y[ii], score[ii]), groups, n_boot, seed)
