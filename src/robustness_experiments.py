"""
Robustness Experiments

    Marker ablation study (XGBoost, reduced feature sets)
    Per-subset detection accuracy breakdown
    Length control analysis

Usage:
    python src/robustness_experiments.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# ── Config ────────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
TEST_SPLIT  = 0.3
MARKER_NAMES = [
    "standardized_structure",
    "predictable_criticism",
    "excessive_balance",
    "linguistic_homogeneity",
    "generic_domain_language",
    "conceptual_feedback",
    "absence_personal_signals",
    "repetition_patterns",
]

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


def load_data() -> pd.DataFrame:
    """Load the combined dataset and add word_count column."""
    df = pd.read_csv(DATA_DIR / "features_cache.csv")
    df["word_count"] = df["review_text"].str.split().str.len()
    return df


# ── Table 8: Marker Ablation ──────────────────────────────────────────────────

def experiment_ablation(df: pd.DataFrame) -> dict:
    """Table 8: Marker ablation — remove correlated markers and retrain XGBoost."""
    print("\n" + "=" * 70)
    print("TABLE 8: MARKER ABLATION STUDY (XGBoost)")
    print("=" * 70)

    y = df["label"].values
    X_full = df[MARKER_NAMES].values
    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )

    neg_count = np.sum(y_train == 0)
    pos_count = np.sum(y_train == 1)
    scale_weight = neg_count / pos_count if pos_count > 0 else 1.0

    def train_eval(features: list) -> tuple:
        X_cfg = df[features].values
        X_tr, X_te, _, _ = train_test_split(
            X_cfg, y, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
        )
        m = XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            scale_pos_weight=scale_weight, eval_metric="logloss",
            random_state=RANDOM_SEED,
        )
        m.fit(X_tr, y_train)
        yp = m.predict(X_te)
        ypr = m.predict_proba(X_te)[:, 1]
        return (float(accuracy_score(y_test, yp)),
                float(roc_auc_score(y_test, ypr)),
                float(f1_score(y_test, yp)))

    # Ablation configurations matching Table 8 in the manuscript
    configs = {
        "All 8 markers":              MARKER_NAMES,
        "Remove standardized_structure": [m for m in MARKER_NAMES if m != "standardized_structure"],
        "Remove generic_domain_language": [m for m in MARKER_NAMES if m != "generic_domain_language"],
        "Remove both (6 markers)":    [m for m in MARKER_NAMES if m not in
                                        ["standardized_structure", "generic_domain_language"]],
        "Top 4 markers only":         ["absence_personal_signals", "repetition_patterns",
                                        "linguistic_homogeneity", "conceptual_feedback"],
        "Top 2 markers only":         ["absence_personal_signals", "repetition_patterns"],
    }

    results = {}
    print(f"\n{'Configuration':<45s} {'N':>3s} {'Acc':>7s} {'AUC':>7s} {'F1':>7s}")
    print("-" * 75)
    for name, features in configs.items():
        acc, auc, f1 = train_eval(features)
        results[name] = {"n_features": len(features), "accuracy": acc, "auc_roc": auc, "f1": f1}
        print(f"{name:<45s} {len(features):>3d} {acc:>7.4f} {auc:>7.4f} {f1:>7.4f}")
    return results


# ── Table 12: Per-subset Accuracy ────────────────────────────────────────────

def experiment_per_subset(df: pd.DataFrame) -> dict:
    """Table 12: Per-subset detection accuracy using the trained XGBoost model."""
    print("\n" + "=" * 70)
    print("TABLE 12: PER-SUBSET DETECTION ACCURACY (XGBoost)")
    print("=" * 70)

    X = df[MARKER_NAMES].values
    y = df["label"].values

    # Reproduce exact train/test split
    _, test_idx = train_test_split(
        np.arange(len(df)), test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )
    X_test  = X[test_idx]
    y_test  = y[test_idx]
    sources = df.iloc[test_idx]["source"].values

    model = joblib.load(PROJECT_ROOT / "models" / "classifier.joblib")
    y_pred = model.predict(X_test)

    subsets = {
        "Human (PeerRead)":              np.array([str(s).startswith("peerread") for s in sources]),
        "AI - Neutral (Gen-Review, GPT-4o)": sources == "genreview_ai_neutral",
        "AI - Adversarial (Claude Sonnet 4.6)": sources == "adversarial_bedrock_claude",
        "AI - Adversarial (GPT 5.4)":    sources == "adversarial_gpt",
    }

    results = {}
    print(f"\n{'Subset':<40s} {'N':>5s} {'Accuracy':>10s} {'Errors':>7s}")
    print("-" * 65)
    for name, mask in subsets.items():
        n = int(mask.sum())
        if n == 0:
            continue
        acc = float(accuracy_score(y_test[mask], y_pred[mask]))
        errors = int((y_test[mask] != y_pred[mask]).sum())
        results[name] = {"n": n, "accuracy": acc, "errors": errors}
        print(f"{name:<40s} {n:>5d} {acc:>10.4f} {errors:>7d}")

    overall_acc = float(accuracy_score(y_test, y_pred))
    print(f"\n{'OVERALL':<40s} {len(y_test):>5d} {overall_acc:>10.4f} "
          f"{int((y_test != y_pred).sum()):>7d}")
    results["Overall"] = {"n": len(y_test), "accuracy": overall_acc,
                          "errors": int((y_test != y_pred).sum())}
    return results


# ── Table 13: Length Control ──────────────────────────────────────────────────

def experiment_length_control(df: pd.DataFrame) -> dict:
    """Table 13: Length control analysis (3 configurations)."""
    print("\n" + "=" * 70)
    print("TABLE 13: LENGTH CONTROL ANALYSIS")
    print("=" * 70)

    y = df["label"].values
    X_full = df[MARKER_NAMES].values
    X_train_full, X_test_full, y_train, y_test = train_test_split(
        X_full, y, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )

    neg_count = np.sum(y_train == 0)
    pos_count = np.sum(y_train == 1)
    scale_weight = neg_count / pos_count if pos_count > 0 else 1.0

    def xgb(scale=scale_weight, n=200, d=5):
        return XGBClassifier(n_estimators=n, max_depth=d, learning_rate=0.1,
                             scale_pos_weight=scale, eval_metric="logloss",
                             random_state=RANDOM_SEED)

    results = {}

    # 1. 8 markers (baseline, no length)
    m1 = xgb(); m1.fit(X_train_full, y_train)
    yp1 = m1.predict(X_test_full); ypr1 = m1.predict_proba(X_test_full)[:, 1]
    results["8 markers (no length)"] = {
        "accuracy": float(accuracy_score(y_test, yp1)),
        "auc_roc":  float(roc_auc_score(y_test, ypr1)),
        "f1":       float(f1_score(y_test, yp1)),
    }

    # 2. 8 markers + length (9th feature)
    X_with_len = df[MARKER_NAMES + ["word_count"]].values
    X_tr_wl, X_te_wl, _, _ = train_test_split(
        X_with_len, y, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )
    m2 = xgb(); m2.fit(X_tr_wl, y_train)
    yp2 = m2.predict(X_te_wl); ypr2 = m2.predict_proba(X_te_wl)[:, 1]
    results["8 markers + length"] = {
        "accuracy": float(accuracy_score(y_test, yp2)),
        "auc_roc":  float(roc_auc_score(y_test, ypr2)),
        "f1":       float(f1_score(y_test, yp2)),
    }

    # 3. Length only
    X_len_only = df[["word_count"]].values
    X_tr_lo, X_te_lo, _, _ = train_test_split(
        X_len_only, y, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )
    m3 = xgb(n=100, d=3); m3.fit(X_tr_lo, y_train)
    yp3 = m3.predict(X_te_lo); ypr3 = m3.predict_proba(X_te_lo)[:, 1]
    results["Length only"] = {
        "accuracy": float(accuracy_score(y_test, yp3)),
        "auc_roc":  float(roc_auc_score(y_test, ypr3)),
        "f1":       float(f1_score(y_test, yp3)),
    }

    # 4. Length-balanced resampling (overlapping range)
    human_wc = df[df["label"] == 0]["word_count"]
    ai_wc    = df[df["label"] == 1]["word_count"]
    low  = max(human_wc.quantile(0.1), ai_wc.quantile(0.1))
    high = min(human_wc.quantile(0.9), ai_wc.quantile(0.9))
    df_bal = df[(df["word_count"] >= low) & (df["word_count"] <= high)]
    X_bal = df_bal[MARKER_NAMES].values
    y_bal = df_bal["label"].values
    X_tr_b, X_te_b, y_tr_b, y_te_b = train_test_split(
        X_bal, y_bal, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y_bal
    )
    sw_b = np.sum(y_tr_b == 0) / max(np.sum(y_tr_b == 1), 1)
    m4 = xgb(scale=sw_b); m4.fit(X_tr_b, y_tr_b)
    yp4 = m4.predict(X_te_b); ypr4 = m4.predict_proba(X_te_b)[:, 1]
    results[f"8 markers, length-balanced (n={len(df_bal)})"] = {
        "length_range": [float(low), float(high)],
        "n": len(df_bal),
        "accuracy": float(accuracy_score(y_te_b, yp4)),
        "auc_roc":  float(roc_auc_score(y_te_b, ypr4)),
        "f1":       float(f1_score(y_te_b, yp4)),
    }

    print(f"\n{'Configuration':<45s} {'Acc':>7s} {'AUC':>7s} {'F1':>7s}")
    print("-" * 65)
    for name, r in results.items():
        print(f"{name:<45s} {r['accuracy']:>7.4f} {r['auc_roc']:>7.4f} {r['f1']:>7.4f}")
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("ROBUSTNESS EXPERIMENTS — Tables 8, 12, 13")
    print("=" * 70)

    df = load_data()
    print(f"Dataset: {len(df)} reviews  "
          f"(human={int((df.label==0).sum())}, AI={int((df.label==1).sum())})")

    all_results = {}
    all_results["table8_ablation"]       = experiment_ablation(df)
    all_results["table12_per_subset"]    = experiment_per_subset(df)
    all_results["table13_length_control"]= experiment_length_control(df)

    out = OUTPUTS_DIR / "robustness_experiments.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to: {out}")
    return all_results


if __name__ == "__main__":
    main()
