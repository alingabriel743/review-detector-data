"""Shared utilities for cross-validation experiments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import MARKER_NAMES, RANDOM_SEED  # noqa: E402

OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = PROJECT_ROOT / "data"


def load_features(path: Path | str | None = None) -> pd.DataFrame:
    """Load the cached marker features dataset (full 7,772 reviews)."""
    path = Path(path) if path else DATA_DIR / "features_cache.csv"
    df = pd.read_csv(path)
    df["n_words"] = df["review_text"].astype(str).str.split().str.len()
    return df


def stratified_split(
    df: pd.DataFrame,
    test_size: float = 0.30,
    seed: int = RANDOM_SEED,
):
    """70/30 stratified split, identical to manuscript settings."""
    train, test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["label"],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def evaluate_binary(y_true, y_pred, y_proba=None) -> dict:
    """Compute standard metrics for a binary classifier.

    Returns a dict ready for JSON serialisation. `y_proba` is the predicted
    probability of class 1; it is only used for AUC-ROC.
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        try:
            metrics["auc_roc"] = float(roc_auc_score(y_true, y_proba))
        except Exception:
            metrics["auc_roc"] = None

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    metrics["confusion_matrix"] = cm  # rows=true, cols=pred
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    metrics["fpr"] = fp / max(1, fp + tn)
    metrics["fnr"] = fn / max(1, fn + tp)
    metrics["n"] = int(tn + fp + fn + tp)
    return metrics


def train_xgb(X_train, y_train, scale_pos_weight: float | None = None):
    """Train XGBoost with the hyperparameters used in the manuscript."""
    from xgboost import XGBClassifier

    if scale_pos_weight is None:
        n0 = int((y_train == 0).sum())
        n1 = int((y_train == 1).sum())
        scale_pos_weight = n0 / max(1, n1)

    clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_SEED,
        eval_metric="logloss",
        n_jobs=-1,
        verbosity=0,
    )
    clf.fit(X_train, y_train)
    return clf


def save_result(name: str, payload: dict) -> Path:
    """Persist an experiment result to outputs/<name>.json."""
    path = OUT_DIR / f"{name}.json"
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    return path


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
