"""Threshold calibration on out-of-fold scores (paper Section V-G).

Youden's J (max TPR - FPR), F1-optimal (max F1 on the PR curve), and cost-sensitive
(min 10*FN + 1*FP).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

COST_FN, COST_FP = 10, 1


def calibrate(y, score) -> dict[str, dict[str, float]]:
    y = np.asarray(y)
    fpr, tpr, thr = roc_curve(y, score)
    j = int(np.argmax(tpr - fpr))
    prec, rec, pthr = precision_recall_curve(y, score)
    f1 = 2 * prec * rec / (prec + rec + 1e-10)
    k = int(np.argmax(f1[:-1]))
    pos, neg = y.sum(), len(y) - y.sum()
    cost = COST_FN * (1 - tpr) * pos + COST_FP * fpr * neg
    c = int(np.argmin(cost))
    return {
        "youden": {"threshold": float(thr[j]), "tpr": float(tpr[j]), "fpr": float(fpr[j])},
        "f1": {"threshold": float(pthr[k]), "precision": float(prec[k]), "recall": float(rec[k]),
               "f1": float(f1[k])},
        "cost_10_1": {"threshold": float(thr[c]), "tpr": float(tpr[c]), "fpr": float(fpr[c])},
    }


def operating_point(y, score, tau: float) -> dict[str, float]:
    y = np.asarray(y); pred = np.asarray(score) >= tau
    tp, fp = (pred & (y == 1)).sum(), (pred & (y == 0)).sum()
    fn = ((~pred) & (y == 1)).sum()
    return {"threshold": tau, "tpr": tp / max(y.sum(), 1), "fpr": fp / max((y == 0).sum(), 1),
            "precision": tp / max(tp + fp, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "flagged_share": pred.mean()}
