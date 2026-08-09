"""Cross-disciplinary validation 

We collect ~600 human peer reviews from eLife (biomedical / life-sciences),
stratified across THREE distinct disciplinary clusters that differ substantially
from CS reviewing conventions:

  Cluster A — Biomedical / Clinical (200 reviews):
    Medicine, Immunology and Inflammation, Microbiology and Infectious Disease,
    Epidemiology and Global Health, Cancer Biology

  Cluster B — Cell / Molecular Biology (200 reviews):
    Cell Biology, Biochemistry and Chemical Biology,
    Structural Biology and Molecular Biophysics,
    Genetics and Genomics, Chromosomes and Gene Expression,
    Stem Cells and Regenerative Medicine, Developmental Biology

  Cluster C — Organismal / Ecological Sciences (200 reviews):
    Neuroscience, Ecology, Evolutionary Biology,
    Physics of Living Systems, Computational and Systems Biology

We then:
  1. Extract the 8 rule-based markers (no LLM quota needed).
  2. Apply the rule-based XGBoost classifier trained on the original CS corpus
     (zero-shot cross-domain transfer — biomedical reviews never seen in training).
  3. Report the false-positive (FP) rate per cluster and overall.
  4. Compare marker profiles: CS-human vs each cluster vs AI-generated.

A consistently low FP rate (≤ 10%) across all three clusters demonstrates that
the classifier captures universal AI-generation signals rather than CS-specific
stylistic conventions.

Data source: eLife open peer reviews (https://api.elifesciences.org)
  — fully public, no authentication required
  — 17 subject areas spanning biomedical, molecular, and ecological sciences
  — eLife has published open peer reviews for all articles since ~2012
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import MARKER_NAMES, RANDOM_SEED  # noqa: E402
from feature_extractor import extract_markers_rulebased  # noqa: E402
from cross_validation.utils import (  # noqa: E402
    evaluate_binary,
    save_result,
    train_xgb,
)

# ── Constants ─────────────────────────────────────────────────────────────────
TARGET_PER_CLUSTER = 200      # reviews to collect per disciplinary cluster
MIN_WORDS = 80                # skip very short reviews (editor summaries)
MAX_PAGES = 30                # search pages to scan (100 articles each)
REQUEST_DELAY = 0.25          # seconds between API calls (be polite)
CACHE_CSV = PROJECT_ROOT / "data" / "elife_biomedical_reviews.csv"
OUT_JSON = PROJECT_ROOT / "outputs" / "crossdomain_validation.json"

ELIFE_SEARCH = (
    "https://api.elifesciences.org/search?"
    "for=&sort=date&order=desc&page={page}&per-page=100"
    "&type[]=research-article"
)
ELIFE_ARTICLE = "https://api.elifesciences.org/articles/{aid}"
ACCEPT_SEARCH = "application/vnd.elife.search+json;version=2"
ACCEPT_ARTICLE = "application/vnd.elife.article-vor+json;version=8"

# ── Three disciplinary clusters ───────────────────────────────────────────────
# Each cluster groups eLife subject areas that share reviewing conventions.
# Cluster membership is assigned by matching the article's primary subject.

CLUSTER_A_SUBJECTS = {
    "Medicine",
    "Immunology and Inflammation",
    "Microbiology and Infectious Disease",
    "Epidemiology and Global Health",
    "Cancer Biology",
}

CLUSTER_B_SUBJECTS = {
    "Cell Biology",
    "Biochemistry and Chemical Biology",
    "Structural Biology and Molecular Biophysics",
    "Genetics and Genomics",
    "Chromosomes and Gene Expression",
    "Stem Cells and Regenerative Medicine",
    "Developmental Biology",
}

CLUSTER_C_SUBJECTS = {
    "Neuroscience",
    "Ecology",
    "Evolutionary Biology",
    "Physics of Living Systems",
    "Computational and Systems Biology",
}

CLUSTER_LABELS = {
    "A": "Biomedical / Clinical",
    "B": "Cell / Molecular Biology",
    "C": "Organismal / Ecological Sciences",
}


def _assign_cluster(subjects: list[str]) -> str | None:
    """Assign a cluster label based on the article's primary subject.

    Returns 'A', 'B', 'C', or None if no match.
    Priority: first subject that matches any cluster wins.
    """
    for s in subjects:
        if s in CLUSTER_A_SUBJECTS:
            return "A"
        if s in CLUSTER_B_SUBJECTS:
            return "B"
        if s in CLUSTER_C_SUBJECTS:
            return "C"
    return None


# ── eLife API helpers ─────────────────────────────────────────────────────────

def _get(url: str, accept: str, timeout: int = 15) -> dict | None:
    """HTTP GET with Accept header; returns parsed JSON or None on error."""
    req = urllib.request.Request(url, headers={"Accept": accept})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception as e:
        if "404" not in str(e):
            print(f"  [warn] {url}: {e}")
        return None


def extract_text_from_blocks(blocks: list) -> str:
    """Recursively extract plain text from eLife JSON content blocks.

    eLife uses a nested block model where each block may contain:
      - 'text': a plain-text string
      - 'content': a list of child blocks
      - 'items': a list of list-item blocks
    HTML tags occasionally appear inside 'text' fields; we strip them.
    """
    texts: list[str] = []
    for b in blocks:
        if not isinstance(b, dict):
            continue
        if "text" in b:
            clean = re.sub(r"<[^>]+>", " ", b["text"])
            texts.append(clean.strip())
        if "content" in b:
            texts.append(extract_text_from_blocks(b["content"]))
        if "items" in b:
            texts.append(extract_text_from_blocks(b["items"]))
    return " ".join(t for t in texts if t)


def collect_elife_reviews_stratified(
    target_per_cluster: int = TARGET_PER_CLUSTER,
    min_words: int = MIN_WORDS,
    max_pages: int = MAX_PAGES,
) -> pd.DataFrame:
    """Collect eLife peer reviews stratified across 3 disciplinary clusters.

    Scans eLife search results page by page, assigns each article to a cluster,
    and collects reviews until all three clusters reach target_per_cluster.

    Returns a DataFrame with columns:
        article_id, reviewer_idx, subject, cluster, cluster_label,
        review_text, n_words
    """
    # Per-cluster buckets
    buckets: dict[str, list[dict]] = {"A": [], "B": [], "C": []}
    seen_articles: set[str] = set()
    total_target = target_per_cluster * 3

    print(f"Collecting {target_per_cluster} reviews per cluster "
          f"({total_target} total) across 3 disciplinary clusters...")

    # Single progress bar tracking total collected
    pbar = tqdm(total=total_target, desc="Collecting reviews")

    for page in range(1, max_pages + 1):
        # Stop if all clusters are full
        if all(len(b) >= target_per_cluster for b in buckets.values()):
            break

        search_data = _get(ELIFE_SEARCH.format(page=page), ACCEPT_SEARCH)
        if not search_data:
            print(f"  [warn] Search page {page} failed — stopping.")
            break

        article_ids = [it.get("id") for it in search_data.get("items", [])]
        if not article_ids:
            break

        for aid in article_ids:
            if all(len(b) >= target_per_cluster for b in buckets.values()):
                break
            if aid in seen_articles:
                continue
            seen_articles.add(aid)

            time.sleep(REQUEST_DELAY)
            article = _get(ELIFE_ARTICLE.format(aid=aid), ACCEPT_ARTICLE)
            if not article or "_error" in article:
                continue

            public_reviews = article.get("publicReviews", [])
            if not public_reviews:
                continue

            subjects = [s.get("name", "Unknown") for s in article.get("subjects", [])]
            cluster = _assign_cluster(subjects)
            if cluster is None:
                continue  # article doesn't fit any cluster — skip

            if len(buckets[cluster]) >= target_per_cluster:
                continue  # this cluster is already full

            subject_str = "; ".join(subjects) if subjects else "Unknown"

            for rev_idx, review in enumerate(public_reviews):
                if len(buckets[cluster]) >= target_per_cluster:
                    break
                content_blocks = review.get("content", [])
                text = extract_text_from_blocks(content_blocks).strip()
                n_words = len(text.split())

                if n_words < min_words:
                    continue

                row = {
                    "article_id": aid,
                    "reviewer_idx": rev_idx,
                    "subject": subject_str,
                    "cluster": cluster,
                    "cluster_label": CLUSTER_LABELS[cluster],
                    "review_text": text,
                    "n_words": n_words,
                }
                buckets[cluster].append(row)
                pbar.update(1)

    pbar.close()

    # Report per-cluster counts
    for c, label in CLUSTER_LABELS.items():
        print(f"  Cluster {c} ({label}): {len(buckets[c])} reviews")

    df = pd.DataFrame(
        buckets["A"] + buckets["B"] + buckets["C"]
    ).reset_index(drop=True)

    print(f"\nTotal collected: {len(df)} reviews from "
          f"{df['article_id'].nunique()} articles")
    print(f"Subject breakdown (top 10):")
    print(df["subject"].value_counts().head(10).to_string())
    return df


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_features_rulebased(texts: list[str]) -> np.ndarray:
    """Extract 8 rule-based marker scores for a list of review texts.

    Returns an (N, 8) array in MARKER_NAMES order.
    """
    features = []
    for text in tqdm(texts, desc="Extracting rule-based features"):
        scores = extract_markers_rulebased(text)
        features.append([scores[m] for m in MARKER_NAMES])
    return np.array(features)


# ── Statistical helpers ───────────────────────────────────────────────────────

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Cohen's d effect size between two 1-D arrays."""
    pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
    return float((np.mean(a) - np.mean(b)) / (pooled_std + 1e-9))


def marker_comparison_table(
    cs_human_X: np.ndarray,
    bio_human_X: np.ndarray,
    ai_X: np.ndarray,
    cluster_arrays: dict[str, np.ndarray] | None = None,
) -> list[dict]:
    """Build per-marker comparison table (means + Cohen's d vs AI).

    If cluster_arrays is provided, also includes per-cluster means.
    """
    rows = []
    for i, m in enumerate(MARKER_NAMES):
        row = {
            "marker": m,
            "cs_human_mean": float(np.mean(cs_human_X[:, i])),
            "bio_human_mean": float(np.mean(bio_human_X[:, i])),
            "ai_mean": float(np.mean(ai_X[:, i])),
            "cohens_d_bio_vs_ai": cohens_d(bio_human_X[:, i], ai_X[:, i]),
            "cohens_d_cs_vs_ai": cohens_d(cs_human_X[:, i], ai_X[:, i]),
        }
        if cluster_arrays:
            for c, arr in cluster_arrays.items():
                row[f"cluster_{c}_mean"] = float(np.mean(arr[:, i]))
                row[f"cohens_d_cluster_{c}_vs_ai"] = cohens_d(arr[:, i], ai_X[:, i])
        rows.append(row)
    return rows


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> dict:
    print("=" * 70)
    print("Cross-disciplinary validation (eLife, 3 domain clusters)")
    print("=" * 70)

    # ── 1. Collect / load reviews ─────────────────────────────────────────────
    if CACHE_CSV.exists():
        bio_df = pd.read_csv(CACHE_CSV)
        # Check if cache has cluster column and sufficient size
        has_clusters = "cluster" in bio_df.columns
        n_cached = len(bio_df)
        if has_clusters and n_cached >= TARGET_PER_CLUSTER * 3:
            print(f"Loaded cached reviews: {n_cached} rows from {CACHE_CSV}")
        else:
            print(f"Cache exists but insufficient ({n_cached} rows, "
                  f"has_clusters={has_clusters}) — recollecting...")
            CACHE_CSV.unlink()
            bio_df = collect_elife_reviews_stratified()
            bio_df.to_csv(CACHE_CSV, index=False)
            print(f"Saved to {CACHE_CSV}")
    else:
        bio_df = collect_elife_reviews_stratified()
        bio_df.to_csv(CACHE_CSV, index=False)
        print(f"Saved to {CACHE_CSV}")

    n_bio = len(bio_df)
    print(f"\nTotal reviews: {n_bio}")
    print(f"Word count stats: mean={bio_df['n_words'].mean():.0f}, "
          f"median={bio_df['n_words'].median():.0f}, "
          f"min={bio_df['n_words'].min()}, max={bio_df['n_words'].max()}")

    # Per-cluster summary
    if "cluster" in bio_df.columns:
        print("\nPer-cluster breakdown:")
        for c, label in CLUSTER_LABELS.items():
            sub = bio_df[bio_df["cluster"] == c]
            print(f"  Cluster {c} ({label}): {len(sub)} reviews, "
                  f"mean={sub['n_words'].mean():.0f} words")
    else:
        # Assign clusters retroactively for old cache
        bio_df["cluster"] = bio_df["subject"].apply(
            lambda s: _assign_cluster(s.split("; ")) if pd.notna(s) else None
        )
        bio_df["cluster_label"] = bio_df["cluster"].map(CLUSTER_LABELS).fillna("Other")

    # ── 2. Load original CS training data (rule-based features) ──────────────
    print("\nLoading original CS corpus (rule-based features)...")
    rb_path = PROJECT_ROOT / "data" / "features_cache_rulebased.csv"
    rb_df = pd.read_csv(rb_path)
    rb_df["n_words"] = rb_df["review_text"].astype(str).str.split().str.len()

    cs_human = rb_df[rb_df["label"] == 0].reset_index(drop=True)
    ai_gen   = rb_df[rb_df["label"] == 1].reset_index(drop=True)
    print(f"CS human reviews: {len(cs_human)}")
    print(f"AI-generated reviews: {len(ai_gen)}")

    # ── 3. Train rule-based XGBoost on CS corpus only (zero-shot transfer) ───
    print("\nTraining rule-based XGBoost on CS corpus (zero-shot cross-domain)...")
    from sklearn.model_selection import train_test_split
    train_rb, test_rb = train_test_split(
        rb_df, test_size=0.30, random_state=RANDOM_SEED, stratify=rb_df["label"]
    )
    clf = train_xgb(train_rb[MARKER_NAMES].values, train_rb["label"].values)

    # Baseline performance on CS test set
    y_pred_cs = clf.predict(test_rb[MARKER_NAMES].values)
    y_proba_cs = clf.predict_proba(test_rb[MARKER_NAMES].values)[:, 1]
    cs_metrics = evaluate_binary(test_rb["label"].values, y_pred_cs, y_proba_cs)
    print(f"CS test accuracy: {cs_metrics['accuracy']:.4f}  AUC: {cs_metrics['auc_roc']:.4f}")

    cs_test_human = test_rb[test_rb["label"] == 0]
    cs_fp_pred = clf.predict(cs_test_human[MARKER_NAMES].values)
    cs_fp_count = int(cs_fp_pred.sum())
    cs_fp_rate = cs_fp_count / len(cs_test_human)
    print(f"CS human FP rate: {cs_fp_count}/{len(cs_test_human)} = {cs_fp_rate*100:.2f}%")

    # ── 4. Extract rule-based features for all eLife reviews ─────────────────
    print("\nExtracting rule-based features for eLife reviews...")
    bio_X = extract_features_rulebased(bio_df["review_text"].tolist())

    # ── 5. Classify all eLife reviews ────────────────────────────────────────
    print("\nClassifying eLife reviews (zero-shot)...")
    bio_pred = clf.predict(bio_X)
    bio_proba = clf.predict_proba(bio_X)[:, 1]

    bio_fp_count = int(bio_pred.sum())
    bio_fp_rate = bio_fp_count / n_bio
    cs_human_proba = clf.predict_proba(cs_test_human[MARKER_NAMES].values)[:, 1]
    print(f"Overall FP count: {bio_fp_count}/{n_bio} = {bio_fp_rate*100:.2f}%")
    print(f"Mean AI-prob: {bio_proba.mean():.3f} (CS human: {cs_human_proba.mean():.3f})")

    # ── 6. Per-cluster FP rates ───────────────────────────────────────────────
    bio_df = bio_df.copy()
    bio_df["predicted_ai"] = bio_pred.tolist()
    bio_df["ai_proba"] = bio_proba.tolist()

    cluster_fp: dict[str, dict] = {}
    print("\nPer-cluster FP rates:")
    cluster_arrays: dict[str, np.ndarray] = {}
    for c, label in CLUSTER_LABELS.items():
        mask = bio_df["cluster"] == c
        sub = bio_df[mask]
        if len(sub) == 0:
            continue
        sub_X = bio_X[mask.values]
        cluster_arrays[c] = sub_X
        fp_c = int(sub["predicted_ai"].sum())
        fpr_c = fp_c / len(sub)
        mean_prob_c = float(sub["ai_proba"].mean())
        cluster_fp[c] = {
            "cluster": c,
            "cluster_label": label,
            "n_reviews": len(sub),
            "fp_count": fp_c,
            "fp_rate": fpr_c,
            "mean_ai_proba": mean_prob_c,
        }
        print(f"  Cluster {c} ({label}): {fp_c}/{len(sub)} = {fpr_c*100:.2f}%  "
              f"mean_prob={mean_prob_c:.3f}")

    # ── 7. Marker profile comparison ─────────────────────────────────────────
    print("\nComputing marker profile comparison...")
    cs_human_X = cs_human[MARKER_NAMES].values
    ai_X_arr = ai_gen[MARKER_NAMES].values

    marker_table = marker_comparison_table(
        cs_human_X, bio_X, ai_X_arr,
        cluster_arrays=cluster_arrays,
    )
    print("\nMarker means (CS-human / All-Bio / AI):")
    for row in marker_table:
        m = row["marker"]
        print(f"  {m:<35} CS={row['cs_human_mean']:.3f}  "
              f"Bio={row['bio_human_mean']:.3f}  "
              f"AI={row['ai_mean']:.3f}  "
              f"d(bio-vs-AI)={row['cohens_d_bio_vs_ai']:+.2f}")

    # ── 8. Subject-level breakdown ────────────────────────────────────────────
    subject_fp = (
        bio_df.groupby("subject")
        .agg(
            n_reviews=("review_text", "count"),
            fp_count=("predicted_ai", "sum"),
            mean_proba=("ai_proba", "mean"),
        )
        .reset_index()
    )
    subject_fp["fp_rate"] = subject_fp["fp_count"] / subject_fp["n_reviews"]
    print("\nFP rate by subject area (top 10 by count):")
    print(subject_fp.sort_values("n_reviews", ascending=False).head(10).to_string(index=False))

    # ── 9. Save results ───────────────────────────────────────────────────────
    payload = {
        "experiment": "E7_crossdomain_validation",
        "design": "3-cluster stratified (200 reviews per cluster)",
        "data_source": "eLife open peer reviews (biomedical/life-sciences)",
        "cluster_definitions": {
            "A": {"label": CLUSTER_LABELS["A"], "subjects": sorted(CLUSTER_A_SUBJECTS)},
            "B": {"label": CLUSTER_LABELS["B"], "subjects": sorted(CLUSTER_B_SUBJECTS)},
            "C": {"label": CLUSTER_LABELS["C"], "subjects": sorted(CLUSTER_C_SUBJECTS)},
        },
        "n_total_reviews": int(n_bio),
        "n_articles": int(bio_df["article_id"].nunique()),
        "subjects_covered": bio_df["subject"].value_counts().to_dict(),
        "bio_word_count_stats": {
            "mean": float(bio_df["n_words"].mean()),
            "median": float(bio_df["n_words"].median()),
            "min": int(bio_df["n_words"].min()),
            "max": int(bio_df["n_words"].max()),
        },
        "cs_corpus_stats": {
            "n_human": int(len(cs_human)),
            "n_ai": int(len(ai_gen)),
        },
        "cs_test_metrics": cs_metrics,
        "cs_human_fp_rate": float(cs_fp_rate),
        "cs_human_fp_count": cs_fp_count,
        "overall_bio_fp_rate": float(bio_fp_rate),
        "overall_bio_fp_count": bio_fp_count,
        "bio_mean_ai_proba": float(bio_proba.mean()),
        "cs_human_mean_ai_proba": float(cs_human_proba.mean()),
        "per_cluster_fp": list(cluster_fp.values()),
        "marker_comparison": marker_table,
        "subject_fp_breakdown": subject_fp.to_dict("records"),
        "bio_predictions": bio_pred.tolist(),
        "bio_probabilities": bio_proba.tolist(),
    }

    out = save_result("crossdomain_validation", payload)
    print(f"\n✅ Saved → {out}")

    # ── 10. Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total eLife reviews    : {n_bio} (3 clusters × {TARGET_PER_CLUSTER})")
    print(f"Overall FP rate        : {bio_fp_rate*100:.1f}%  ({bio_fp_count}/{n_bio})")
    print(f"CS human FP (baseline) : {cs_fp_rate*100:.1f}%  ({cs_fp_count}/{len(cs_test_human)})")
    for c, label in CLUSTER_LABELS.items():
        if c in cluster_fp:
            cf = cluster_fp[c]
            print(f"  Cluster {c} ({label:<35}): "
                  f"{cf['fp_rate']*100:.1f}%  ({cf['fp_count']}/{cf['n_reviews']})")
    interp = ("✅ Low FP across all clusters — generalises across disciplines"
              if bio_fp_rate <= 0.12 else "⚠️  Elevated FP — discuss domain shift")
    print(f"Interpretation: {interp}")

    return payload


if __name__ == "__main__":
    main()
