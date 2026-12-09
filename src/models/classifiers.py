"""Random Forest and Logistic Regression, as specified in Section V-D (Model Hyperparameters).

RF: T = 200 trees, max_depth = 8, class_weight = 'balanced', n_jobs = -1, per-fold seed.
LR: class_weight = 'balanced', max_iter = 1000, L2 with C = 1.0, per-fold seed.
Features are MinMax-scaled; the scaler is fitted on the training fold only (see src.evaluation.cv).
"""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

RF_PARAMS = dict(n_estimators=200, max_depth=8, class_weight="balanced", n_jobs=-1)
LR_PARAMS = dict(class_weight="balanced", max_iter=1000, C=1.0)


def make_rf(seed: int = 42, **overrides) -> RandomForestClassifier:
    return RandomForestClassifier(**{**RF_PARAMS, **overrides}, random_state=seed)


def make_lr(seed: int = 42, **overrides) -> LogisticRegression:
    return LogisticRegression(**{**LR_PARAMS, **overrides}, random_state=seed)
