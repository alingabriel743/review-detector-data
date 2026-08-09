"""Temporal robustness check on recent human reviews

Validates that the classifier trained on 2016-17 PeerRead reviews still
performs well on contemporary human writing by evaluating on ICLR 2024
reviews (scraped via the OpenReview public API).

Procedure:
  1. Scrape ~200 human reviews from ICLR 2024 via OpenReview public API (no login needed).
  2. Concatenate summary + strengths + weaknesses + questions into a single review text
     (same structure as the PeerRead format used in training).
  3. Extract markers using the rule-based extractor (no LLM quota needed).
  4. Classify with the trained XGBoost model (trained on original LLM-based features).
  5. Report: FP rate (recent human reviews classified as AI), marker score comparison
     (PeerRead 2016-17 human vs. ICLR 2024 human vs. AI-generated).

Note: We use the rule-based extractor here (not LLM-based) to avoid Gemini quota.
The rule-based XGBoost achieves 98.63% accuracy vs 99.66% for LLM-based, so results
are directionally valid. We note this limitation explicitly in the response.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import MARKER_NAMES, RANDOM_SEED  # noqa: E402
from feature_extractor import extract_markers_rulebased  # noqa: E402
from cross_validation.utils import load_features, save_result, stratified_split, train_xgb  # noqa: E402

N_REVIEWS = 200
CACHE_CSV = PROJECT_ROOT / "data" / "recent_reviews_iclr2024.csv"
OUT_JSON = PROJECT_ROOT / "outputs" / "recent_reviews.json"


def get_review_text(review_note) -> str:
    """Concatenate the text fields of an ICLR 2024 review into a single string."""
    def _val(field: str) -> str:
        v = review_note.content.get(field, {})
        if isinstance(v, dict):
            return str(v.get("value", "")).strip()
        return str(v).strip()

    parts = []
    for field in ["summary", "strengths", "weaknesses", "questions"]:
        text = _val(field)
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def scrape_iclr2024_reviews(n: int = N_REVIEWS) -> pd.DataFrame:
    """Fetch n human reviews from ICLR 2024 via OpenReview API v2."""
    if CACHE_CSV.exists():
        cached = pd.read_csv(CACHE_CSV)
        if len(cached) >= n:
            print(f"Loaded {len(cached)} cached ICLR 2024 reviews from {CACHE_CSV}")
            return cached.head(n)

    import openreview
    client = openreview.api.OpenReviewClient(baseurl="https://api2.openreview.net")

    print(f"Fetching ICLR 2024 submissions...")
    # Fetch submissions — API limit is 1000 per request; 500 is plenty to get 200 reviews
    submissions = client.get_notes(
        invitation="ICLR.cc/2024/Conference/-/Submission",
        limit=500,
    )
    print(f"  Found {len(submissions)} submissions")

    rows = []
    for sub in tqdm(submissions, desc="Fetching reviews"):
        if len(rows) >= n:
            break
        try:
            replies = client.get_notes(forum=sub.id, limit=30)
            for reply in replies:
                invitations = getattr(reply, "invitations", [])
                if any("Official_Review" in inv for inv in invitations):
                    text = get_review_text(reply)
                    if len(text.split()) >= 50:  # skip very short reviews
                        rows.append({
                            "review_text": text,
                            "paper_id": sub.id,
                            "source": "iclr_2024",
                            "label": 0,  # human
                        })
            time.sleep(0.05)  # gentle rate limiting
        except Exception as e:
            continue

    df = pd.DataFrame(rows).head(n)
    df.to_csv(CACHE_CSV, index=False)
    print(f"Saved {len(df)} reviews to {CACHE_CSV}")
    return df


def main():
    print("=" * 70)
    print("Recent human reviews temporal robustness check")
    print("     Source: ICLR 2024 (OpenReview public API)")
    print("     Extractor: rule-based (no LLM quota needed)")
    print("=" * 70)

    # ── Step 1: Scrape recent reviews ─────────────────────────────────────────
    recent_df = scrape_iclr2024_reviews(N_REVIEWS)
    print(f"\nRecent reviews: {len(recent_df)} from ICLR 2024")
    print(f"  Avg word count: {recent_df['review_text'].str.split().str.len().mean():.0f}")

    # ── Step 2: Extract rule-based features ──────────────────────────────────
    print(f"\nExtracting rule-based features for {len(recent_df)} reviews...")
    recent_features = []
    for text in tqdm(recent_df["review_text"].tolist(), desc="Rule-based extraction"):
        recent_features.append(extract_markers_rulebased(text))
    recent_X = np.array([[f[m] for m in MARKER_NAMES] for f in recent_features])

    # ── Step 3: Train XGBoost on rule-based features ──────────────────────────
    print("\nTraining XGBoost on rule-based features (same split as E3)...")
    df_all = load_features()
    train, test = stratified_split(df_all)

    # Extract rule-based features for training set
    # Use the cached rule-based features
    rb_cache = PROJECT_ROOT / "data" / "features_cache_rulebased.csv"
    rb_all = pd.read_csv(rb_cache)
    rb_all["label"] = df_all["label"].values

    rb_train, rb_test = stratified_split(rb_all)

    clf = train_xgb(rb_train[MARKER_NAMES].values, rb_train["label"].values)

    # ── Step 4: Classify recent reviews ──────────────────────────────────────
    y_pred = clf.predict(recent_X)
    y_proba = clf.predict_proba(recent_X)[:, 1]

    fp_count = int(y_pred.sum())
    fp_rate = fp_count / len(y_pred)
    print(f"\nRecent ICLR 2024 reviews classified as AI: {fp_count}/{len(y_pred)} "
          f"(FP rate = {fp_rate:.4f} = {fp_rate*100:.2f}%)")

    # ── Step 5: Compare marker scores ─────────────────────────────────────────
    # PeerRead 2016-17 human (rule-based)
    peerread_human_means = {m: float(rb_test[rb_test["label"] == 0][m].mean()) for m in MARKER_NAMES}
    # ICLR 2024 human (rule-based)
    recent_means = {m: float(np.mean([f[m] for f in recent_features])) for m in MARKER_NAMES}
    # AI-generated (rule-based)
    ai_means = {m: float(rb_test[rb_test["label"] == 1][m].mean()) for m in MARKER_NAMES}

    print(f"\n{'Marker':<35} {'PeerRead-2017':>14} {'ICLR-2024':>10} {'AI':>8} {'Δ(2024-2017)':>13}")
    print("-" * 83)
    for m in MARKER_NAMES:
        delta = recent_means[m] - peerread_human_means[m]
        print(f"{m:<35} {peerread_human_means[m]:>14.3f} {recent_means[m]:>10.3f} "
              f"{ai_means[m]:>8.3f} {delta:>+13.3f}")

    # ── Step 6: Compare FP rates ──────────────────────────────────────────────
    y_pred_peerread = clf.predict(rb_test[rb_test["label"] == 0][MARKER_NAMES].values)
    peerread_fp_rate = float(y_pred_peerread.sum()) / len(y_pred_peerread)
    print(f"\nPeerRead 2016-17 human FP rate (rule-based): {peerread_fp_rate:.4f} ({peerread_fp_rate*100:.2f}%)")
    print(f"ICLR 2024 human FP rate (rule-based):        {fp_rate:.4f} ({fp_rate*100:.2f}%)")

    # ── Step 7: Word count stats ──────────────────────────────────────────────
    peerread_wc = test[test["label"] == 0]["review_text"].str.split().str.len().mean()
    recent_wc = recent_df["review_text"].str.split().str.len().mean()
    print(f"\nWord count — PeerRead 2016-17: {peerread_wc:.0f}, ICLR 2024: {recent_wc:.0f}")

    payload = {
        "experiment": "E5_recent_reviews",
        "source": "ICLR 2024 (OpenReview public API)",
        "extractor": "rule-based (no LLM)",
        "n_recent": int(len(recent_df)),
        "fp_count": fp_count,
        "fp_rate_recent": float(fp_rate),
        "fp_rate_peerread_rulebased": float(peerread_fp_rate),
        "word_count_peerread_2017": float(peerread_wc),
        "word_count_iclr_2024": float(recent_wc),
        "marker_means": {
            "peerread_2017_human_rulebased": peerread_human_means,
            "iclr_2024_human_rulebased": recent_means,
            "ai_generated_rulebased": ai_means,
        },
        "predictions": y_pred.tolist(),
        "probabilities": y_proba.tolist(),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved → {OUT_JSON}")
    return payload


if __name__ == "__main__":
    main()
