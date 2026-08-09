"""EGU geoscience validation on deduplicated reviews — Section 4.11.

The raw EGU collection (data/egu_geoscience_reviews.csv) contains duplicate
RC segments. This script deduplicates on review_text (101 unique reviews
from 74 preprints), re-extracts rule-based markers and evaluates the
CS-trained rule-based XGBoost classifier, reporting corrected FP rates.

Output: outputs/e7b_egu_dedup.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import MARKER_NAMES  # noqa: E402
from feature_extractor import extract_markers_rulebased  # noqa: E402
from cross_validation.utils import load_features, save_result, stratified_split, train_xgb  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"


def main():
    print("=" * 70)
    print("E7b — EGU geoscience validation (deduplicated)")
    print("=" * 70)

    # ── Deduplicate the EGU corpus ───────────────────────────────────────────
    egu = pd.read_csv(DATA_DIR / "egu_geoscience_reviews.csv")
    egu_d = egu.drop_duplicates(subset=["review_text"]).reset_index(drop=True)
    print(f"Original rows: {len(egu)} → unique reviews: {len(egu_d)} "
          f"from {egu_d['preprint_id'].nunique()} preprints")

    subjects = egu_d["subject"].value_counts().to_dict()
    words = egu_d["review_text"].astype(str).str.split().str.len()

    # ── Extract rule-based markers ──────────────────────────────────────────
    feats = pd.DataFrame([extract_markers_rulebased(t) for t in egu_d["review_text"]])
    egu_d = pd.concat([egu_d, feats[MARKER_NAMES]], axis=1)

    # ── Train the CS rule-based classifier (same protocol as §4.13/§4.12) ───
    cs = load_features(DATA_DIR / "features_cache_rulebased.csv")
    train, test = stratified_split(cs)
    clf = train_xgb(train[MARKER_NAMES].values, train["label"].values)

    # baseline FP on CS human test reviews
    cs_human_test = test[test["label"] == 0]
    cs_fp = int(clf.predict(cs_human_test[MARKER_NAMES].values).sum())

    # ── Classify EGU (all human → predictions of 1 are FPs) ────────────────
    preds = clf.predict(egu_d[MARKER_NAMES].values)
    proba = clf.predict_proba(egu_d[MARKER_NAMES].values)[:, 1]
    egu_d = egu_d.assign(pred=preds, ai_proba=proba)

    fp_total = int(preds.sum())
    by_subject = (
        egu_d.groupby("subject")
        .agg(n=("pred", "size"), fp=("pred", "sum"), mean_proba=("ai_proba", "mean"))
        .assign(fp_rate=lambda d: (d["fp"] / d["n"]).round(4))
        .round(4)
        .sort_values("n", ascending=False)
    )

    # ── Marker profile vs. AI-generated (rule-based features) ───────────────
    ai = cs[cs["label"] == 1]
    profile = []
    for m in MARKER_NAMES:
        e_mu, e_sd = egu_d[m].mean(), egu_d[m].std()
        a_mu, a_sd = ai[m].mean(), ai[m].std()
        pooled = np.sqrt((e_sd**2 + a_sd**2) / 2)
        profile.append({
            "marker": m,
            "egu_mean": round(float(e_mu), 3),
            "ai_mean": round(float(a_mu), 3),
            "cohens_d_egu_vs_ai": round(float((e_mu - a_mu) / pooled), 2) if pooled > 0 else None,
        })

    print(f"\nEGU FP rate (dedup): {fp_total}/{len(egu_d)} = {fp_total/len(egu_d):.2%}")
    print(f"CS human baseline FP: {cs_fp}/{len(cs_human_test)} = {cs_fp/len(cs_human_test):.2%}")
    print("\nPer subject:")
    print(by_subject)

    payload = {
        "experiment": "E7b_EGU_dedup",
        "original_rows": int(len(egu)),
        "unique_reviews": int(len(egu_d)),
        "n_preprints": int(egu_d["preprint_id"].nunique()),
        "subjects": subjects,
        "word_stats": {
            "mean": round(float(words.mean()), 1),
            "median": float(words.median()),
            "min": int(words.min()),
            "max": int(words.max()),
        },
        "fp_count": fp_total,
        "fp_rate": round(fp_total / len(egu_d), 4),
        "mean_ai_proba": round(float(proba.mean()), 4),
        "cs_human_baseline_fp_rate": round(cs_fp / len(cs_human_test), 4),
        "by_subject": by_subject.reset_index().to_dict(orient="records"),
        "marker_profile": profile,
    }
    out = save_result("egu_dedup", payload)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
