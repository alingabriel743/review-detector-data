"""Propensity-score length matching

A more rigorous length control than subsampling: 1:1 nearest-neighbour
matching on log(word_count) pairs each AI review with the closest human
review, then retrains and evaluates XGBoost on the matched dataset.

We use 1:1 nearest-neighbour matching on log(word_count) to pair each
AI-generated review with the closest human review, then retrain and evaluate
XGBoost on the matched dataset.

Additionally we test the "extreme groups" scenario (longest human vs shortest
AI)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import MARKER_NAMES, RANDOM_SEED  # noqa: E402
from cross_validation.utils import (  # noqa: E402
    evaluate_binary,
    load_features,
    save_result,
    train_xgb,
)
from sklearn.model_selection import train_test_split  # noqa: E402


def propensity_match_on_length(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """1:1 nearest-neighbour matching on log(word_count).

    For each AI review, find the closest human review (by |log(n_words)|
    distance) without replacement. Returns the matched dataset.
    """
    ai = df[df["label"] == 1].copy().reset_index(drop=True)
    human = df[df["label"] == 0].copy().reset_index(drop=True)

    ai["log_words"] = np.log1p(ai["n_words"])
    human["log_words"] = np.log1p(human["n_words"])

    rng = np.random.default_rng(seed)
    human_shuffled = human.sample(frac=1, random_state=seed).reset_index(drop=True)

    matched_human_indices = []
    used = set()

    for _, ai_row in ai.iterrows():
        dists = np.abs(human_shuffled["log_words"].values - ai_row["log_words"])
        # Mask already-used
        for u in used:
            dists[u] = np.inf
        best = int(np.argmin(dists))
        matched_human_indices.append(best)
        used.add(best)

    matched_human = human_shuffled.iloc[matched_human_indices].reset_index(drop=True)
    matched = pd.concat([ai, matched_human], ignore_index=True)
    return matched


def extreme_groups_test(df: pd.DataFrame) -> dict:
    """Longest human reviews vs shortest AI reviews.

    Takes the top-N longest human reviews and the bottom-N shortest AI reviews
    (where N = min of the two group sizes), trains XGBoost, and evaluates.
    This is the hardest length-confound scenario.
    """
    human = df[df["label"] == 0].sort_values("n_words", ascending=False)
    ai = df[df["label"] == 1].sort_values("n_words", ascending=True)
    n = min(len(human), len(ai), 300)  # cap at 300 per class for speed
    sub = pd.concat([human.head(n), ai.head(n)], ignore_index=True)

    train, test = train_test_split(
        sub, test_size=0.30, random_state=RANDOM_SEED, stratify=sub["label"]
    )
    clf = train_xgb(
        train[MARKER_NAMES].values,
        train["label"].values,
    )
    y_pred = clf.predict(test[MARKER_NAMES].values)
    y_proba = clf.predict_proba(test[MARKER_NAMES].values)[:, 1]
    metrics = evaluate_binary(test["label"].values, y_pred, y_proba)
    metrics["n_per_class"] = n
    metrics["human_word_range"] = [
        int(human.head(n)["n_words"].min()),
        int(human.head(n)["n_words"].max()),
    ]
    metrics["ai_word_range"] = [
        int(ai.head(n)["n_words"].min()),
        int(ai.head(n)["n_words"].max()),
    ]
    return metrics


def main():
    print("=" * 70)
    print("Propensity-score length matching")
    print("=" * 70)

    df = load_features()

    # ── 1. Propensity-matched dataset ────────────────────────────────────────
    print("Building propensity-matched dataset (1:1 on log word count)...")
    matched = propensity_match_on_length(df)
    print(f"Matched dataset: {len(matched)} reviews ({(matched['label']==0).sum()} human, "
          f"{(matched['label']==1).sum()} AI)")
    print(f"  Human word count: mean={matched[matched['label']==0]['n_words'].mean():.0f}, "
          f"std={matched[matched['label']==0]['n_words'].std():.0f}")
    print(f"  AI word count:    mean={matched[matched['label']==1]['n_words'].mean():.0f}, "
          f"std={matched[matched['label']==1]['n_words'].std():.0f}")

    train, test = train_test_split(
        matched, test_size=0.30, random_state=RANDOM_SEED, stratify=matched["label"]
    )
    clf = train_xgb(train[MARKER_NAMES].values, train["label"].values)
    y_pred = clf.predict(test[MARKER_NAMES].values)
    y_proba = clf.predict_proba(test[MARKER_NAMES].values)[:, 1]
    psm_metrics = evaluate_binary(test["label"].values, y_pred, y_proba)
    psm_metrics["n_matched_total"] = int(len(matched))
    psm_metrics["human_mean_words"] = float(matched[matched["label"] == 0]["n_words"].mean())
    psm_metrics["ai_mean_words"] = float(matched[matched["label"] == 1]["n_words"].mean())

    print(f"\nPSM test accuracy: {psm_metrics['accuracy']:.4f}")
    print(f"AUC-ROC: {psm_metrics['auc_roc']:.4f}")
    print(f"F1: {psm_metrics['f1']:.4f}")
    print(f"FPR: {psm_metrics['fpr']:.4f}   FNR: {psm_metrics['fnr']:.4f}")

    # ── 2. Extreme groups test ────────────────────────────────────────────────
    print("\nRunning extreme groups test (longest human vs shortest AI)...")
    extreme_metrics = extreme_groups_test(df)
    print(f"Extreme groups accuracy: {extreme_metrics['accuracy']:.4f}")
    print(f"Human word range: {extreme_metrics['human_word_range']}")
    print(f"AI word range:    {extreme_metrics['ai_word_range']}")

    # ── 3. Length-only baseline (already in manuscript, reproduced here) ─────
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    train_full, test_full = train_test_split(
        df, test_size=0.30, random_state=RANDOM_SEED, stratify=df["label"]
    )
    lr_len = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
    ])
    lr_len.fit(train_full[["n_words"]], train_full["label"])
    y_pred_len = lr_len.predict(test_full[["n_words"]])
    y_proba_len = lr_len.predict_proba(test_full[["n_words"]])[:, 1]
    len_only_metrics = evaluate_binary(test_full["label"].values, y_pred_len, y_proba_len)
    print(f"\nLength-only baseline accuracy: {len_only_metrics['accuracy']:.4f}")

    payload = {
        "experiment": "E4_propensity_matching",
        "psm_metrics": psm_metrics,
        "extreme_groups_metrics": extreme_metrics,
        "length_only_baseline": len_only_metrics,
    }
    out = save_result("propensity_matching", payload)
    print(f"\nSaved → {out}")
    return payload


if __name__ == "__main__":
    main()
