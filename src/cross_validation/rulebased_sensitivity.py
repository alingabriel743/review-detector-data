"""Sensitivity check using the deterministic rule-based feature extractor

Verifies that the marker representation generalizes beyond the Claude LLM
used at extraction time by re-extracting all markers with the rule-based
extractor and re-evaluating the trained XGBoost classifier.

We re-extract markers for every review using the deterministic rule-based
extractor in `feature_extractor.py`, then:

  1. Train XGBoost on rule-based features and evaluate on the same test
     split as the manuscript.
  2. Compute Pearson correlations between LLM-based and rule-based scores
     for each of the 8 markers.
  3. Report per-subset accuracy on the test set so we can see whether the
     adversarial Claude reviews are still detected when the extractor is
     no longer Claude.

This is a *sensitivity*, not a replacement: it shows that the feature
representation generalizes beyond the specific LLM used at extraction time.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import MARKER_NAMES  # noqa: E402
from feature_extractor import extract_markers_rulebased  # noqa: E402

from cross_validation.utils import (  # noqa: E402
    evaluate_binary,
    load_features,
    save_result,
    stratified_split,
    train_xgb,
)


def extract_rule_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the rule-based extractor on every review."""
    cache = PROJECT_ROOT / "data" / "features_cache_rulebased.csv"
    if cache.exists():
        cached = pd.read_csv(cache)
        if len(cached) == len(df):
            print(f"Loaded cached rule-based features from {cache}")
            return cached
    print("Extracting rule-based markers for every review...")
    rows = []
    for text in tqdm(df["review_text"].astype(str), total=len(df)):
        rows.append(extract_markers_rulebased(text))
    rb = pd.DataFrame(rows)
    out = df[["label", "source", "paper_id", "review_text"]].copy().reset_index(drop=True)
    for m in MARKER_NAMES:
        out[m] = rb[m].values
    out.to_csv(cache, index=False)
    print(f"Saved rule-based feature cache to {cache}")
    return out


def per_subset_accuracy(test_df: pd.DataFrame, y_pred: np.ndarray) -> dict:
    """Accuracy broken down by `source` (Human / Neutral / Adversarial Claude / GPT)."""
    out = {}
    for src, idx in test_df.groupby("source").groups.items():
        sub_pred = y_pred[idx]
        sub_true = test_df.loc[idx, "label"].values
        acc = float((sub_pred == sub_true).mean())
        errors = int((sub_pred != sub_true).sum())
        out[str(src)] = {"n": int(len(idx)), "accuracy": acc, "errors": errors}
    return out


def correlation_llm_vs_rule(llm_df: pd.DataFrame, rule_df: pd.DataFrame) -> dict:
    """Pearson r and Spearman ρ for each marker between the two extractors."""
    from scipy.stats import pearsonr, spearmanr

    # Align by index
    out = {}
    for m in MARKER_NAMES:
        a = llm_df[m].astype(float).values
        b = rule_df[m].astype(float).values
        r_p, _ = pearsonr(a, b)
        r_s, _ = spearmanr(a, b)
        out[m] = {
            "pearson_r": float(r_p),
            "spearman_rho": float(r_s),
            "llm_mean": float(np.mean(a)),
            "rule_mean": float(np.mean(b)),
            "llm_std": float(np.std(a)),
            "rule_std": float(np.std(b)),
        }
    return out


def main():
    print("=" * 70)
    print("Rule-based extractor sensitivity check")
    print("=" * 70)

    llm_df = load_features()
    rule_df = extract_rule_features(llm_df)

    # Use identical 70/30 split (same seed) for fair comparison
    train_idx, test_idx = stratified_split(llm_df.assign(_idx=np.arange(len(llm_df))))
    train_indices = train_idx["_idx"].values
    test_indices = test_idx["_idx"].values

    rule_train = rule_df.iloc[train_indices].reset_index(drop=True)
    rule_test = rule_df.iloc[test_indices].reset_index(drop=True)

    X_tr = rule_train[MARKER_NAMES].astype(float).values
    y_tr = rule_train["label"].values.astype(int)
    X_te = rule_test[MARKER_NAMES].astype(float).values
    y_te = rule_test["label"].values.astype(int)

    print("Training XGBoost on rule-based features...")
    clf = train_xgb(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    y_proba = clf.predict_proba(X_te)[:, 1]
    metrics = evaluate_binary(y_te, y_pred, y_proba)

    print(f"Test accuracy (rule-based): {metrics['accuracy']:.4f}")
    print(f"AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"FPR: {metrics['fpr']:.4f}    FNR: {metrics['fnr']:.4f}")
    subset_acc = per_subset_accuracy(rule_test, y_pred)
    print("Per-subset accuracy:")
    for src, info in subset_acc.items():
        print(f"  {src}: {info['accuracy']:.4f} ({info['errors']} errors of {info['n']})")

    print("\nLLM-vs-rule correlation per marker:")
    corr = correlation_llm_vs_rule(llm_df, rule_df)
    for m, c in corr.items():
        print(f"  {m:30s}  r={c['pearson_r']:+.3f}  ρ={c['spearman_rho']:+.3f}")

    # Per-subset divergence (does Claude-the-extractor systematically over-score
    # Claude-generated text?). If yes, expect rule-based scores to be lower for
    # the `adversarial_bedrock_claude` subset relative to LLM scores by more
    # than the gap on `adversarial_gpt`.
    by_subset_means = {}
    for src in llm_df["source"].unique():
        idx = llm_df["source"] == src
        means_llm = {m: float(llm_df.loc[idx, m].mean()) for m in MARKER_NAMES}
        means_rule = {m: float(rule_df.loc[idx, m].mean()) for m in MARKER_NAMES}
        diffs = {m: means_llm[m] - means_rule[m] for m in MARKER_NAMES}
        by_subset_means[str(src)] = {
            "n": int(idx.sum()),
            "llm_mean": means_llm,
            "rule_mean": means_rule,
            "llm_minus_rule": diffs,
            "llm_minus_rule_mean": float(np.mean(list(diffs.values()))),
        }

    print("\nMean (LLM - Rule) marker score per source:")
    for src, info in by_subset_means.items():
        print(f"  {src:35s}  Δ̄={info['llm_minus_rule_mean']:+.3f}  (n={info['n']})")

    payload = {
        "experiment": "E3_rulebased_sensitivity",
        "test_metrics_rulebased": metrics,
        "per_subset_accuracy_rulebased": subset_acc,
        "marker_correlations_llm_vs_rule": corr,
        "subset_score_divergence": by_subset_means,
        "n_train": int(len(rule_train)),
        "n_test": int(len(rule_test)),
    }
    out = save_result("rulebased_sensitivity", payload)
    print(f"\nSaved → {out}")
    return payload


if __name__ == "__main__":
    main()
