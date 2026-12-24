"""Classifier factories with the paper's grid-search spaces, tuned with paper-grouped inner CV."""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from common import RANDOM_SEED

GRIDS = {
    "XGBoost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
    },
    "RandomForest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    },
    "LightGBM": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1],
        "num_leaves": [15, 31, 63],
        "subsample": [0.8, 1.0],
    },
    "LogisticRegression": {
        "lr__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "lr__l1_ratio": [0.0, 0.5, 1.0],
    },
}

# Modal configuration selected by the nested, manuscript-grouped grid search in E01
# (verified after each E01 run); used where re-tuning per experiment is not needed.
FIXED_XGB = dict(n_estimators=200, max_depth=7, learning_rate=0.1, subsample=0.8)


def base_model(name: str, y_train):
    w = float((y_train == 0).sum()) / max(1, int((y_train == 1).sum()))
    if name == "XGBoost":
        return XGBClassifier(eval_metric="logloss", random_state=RANDOM_SEED,
                             scale_pos_weight=w, n_jobs=1, verbosity=0)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=RANDOM_SEED, class_weight={0: 1.0, 1: w}, n_jobs=1)
    if name == "LightGBM":
        return LGBMClassifier(random_state=RANDOM_SEED, scale_pos_weight=w, verbose=-1, subsample_freq=1, n_jobs=1)
    if name == "LogisticRegression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(random_state=RANDOM_SEED, class_weight={0: 1.0, 1: w},
                                      max_iter=5000, solver="saga")),
        ])
    raise ValueError(name)


def tuned(name: str, X, y, groups, inner_splits: int = 3):
    """Grid search restricted to the training data, with paper-grouped inner folds."""
    cv = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=RANDOM_SEED)
    gs = GridSearchCV(base_model(name, y), GRIDS[name], cv=cv, scoring="roc_auc", n_jobs=12)
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_, gs.best_params_


def fixed_xgb(X, y, **overrides):
    m = base_model("XGBoost", y)
    m.set_params(**{**FIXED_XGB, **overrides})
    m.fit(X, y)
    return m


def predict(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]
