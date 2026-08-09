"""Cross-LLM feature extraction using Gemini — Section 3.4.

Quantifies self-recognition bias by re-extracting markers using Gemini
(a different model family from the Claude extractor used in training)
for Claude-generated, GPT-generated and human reviews.

We already ran the rule-based check (E3). This script uses Gemini
(gemini-3.1-pro-preview) — a completely different model family — to
re-extract markers for:
  (a) A subsample of Claude-generated adversarial reviews (n=100)
  (b) A subsample of GPT-generated adversarial reviews (n=100)
  (c) A subsample of human reviews (n=100)

Then we compare:
  - LLM-based (Claude extractor) scores vs Gemini scores per source
  - If Claude inflates scores for its own outputs, the Claude-adversarial
    subset should show larger LLM-Gemini divergence than GPT-adversarial.

This directly quantifies self-recognition bias using an independent
model family.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import GOOGLE_API_KEY, GOOGLE_MODEL, MARKER_NAMES, RANDOM_SEED  # noqa: E402
from feature_extractor import extract_markers_gemini  # noqa: E402
from cross_validation.utils import load_features, save_result  # noqa: E402

N_PER_GROUP = 100
CACHE = PROJECT_ROOT / "data" / "features_gemini_crossllm.csv"
MAX_WORKERS = 5


def extract_gemini_batch(texts: list[str], desc: str = "Extracting") -> list[dict]:
    """Extract markers using Gemini for a list of texts, with caching."""
    results = [None] * len(texts)

    def _one(args):
        idx, text = args
        scores = extract_markers_gemini(text)
        time.sleep(0.3)
        return idx, scores

    work = [(i, t) for i, t in enumerate(texts)]
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_one, item): item[0] for item in work}
        for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
            idx, scores = future.result()
            results[idx] = scores
    return results


def main():
    print("=" * 70)
    print("Cross-LLM extraction using Gemini (self-recognition bias)")
    print("=" * 70)

    df = load_features()
    rng = np.random.default_rng(RANDOM_SEED + 99)

    # Sample subsets
    groups = {
        "adversarial_bedrock_claude": df[df["source"] == "adversarial_bedrock_claude"].sample(
            n=N_PER_GROUP, random_state=RANDOM_SEED
        ),
        "adversarial_gpt": df[df["source"] == "adversarial_gpt"].sample(
            n=N_PER_GROUP, random_state=RANDOM_SEED
        ),
        "human_peerread": df[df["source"] == "peerread_iclr_2017"].sample(
            n=N_PER_GROUP, random_state=RANDOM_SEED
        ),
    }

    # Check cache
    if CACHE.exists():
        cached = pd.read_csv(CACHE)
        expected = sum(len(g) for g in groups.values())
        if len(cached) == expected:
            print(f"Loaded cached Gemini features from {CACHE}")
            gemini_df = cached
        else:
            gemini_df = None
    else:
        gemini_df = None

    if gemini_df is None:
        all_rows = []
        for group_name, group_df in groups.items():
            print(f"\nExtracting Gemini features for {group_name} (n={len(group_df)})...")
            texts = group_df["review_text"].astype(str).tolist()
            scores_list = extract_gemini_batch(texts, desc=f"  {group_name}")
            for i, scores in enumerate(scores_list):
                row = {"source": group_name}
                row.update(scores)
                # Also store the LLM-based (Claude) scores for comparison
                orig_row = group_df.iloc[i]
                for m in MARKER_NAMES:
                    row[f"claude_{m}"] = float(orig_row[m])
                all_rows.append(row)
        gemini_df = pd.DataFrame(all_rows)
        gemini_df.to_csv(CACHE, index=False)
        print(f"\nSaved Gemini features to {CACHE}")

    # Compute divergence: Claude extractor vs Gemini extractor
    print("\n── Divergence: Claude extractor vs Gemini extractor ──")
    print(f"{'Source':<35} {'Mean |Δ| (all markers)':>25} {'Max |Δ|':>10}")
    print("-" * 75)

    divergence_by_source = {}
    for src in groups.keys():
        sub = gemini_df[gemini_df["source"] == src]
        diffs = {}
        for m in MARKER_NAMES:
            claude_vals = sub[f"claude_{m}"].values
            gemini_vals = sub[m].values
            diffs[m] = float(np.mean(np.abs(claude_vals - gemini_vals)))
        mean_diff = float(np.mean(list(diffs.values())))
        max_diff = float(max(diffs.values()))
        divergence_by_source[src] = {
            "per_marker": diffs,
            "mean_abs_diff": mean_diff,
            "max_abs_diff": max_diff,
            "n": int(len(sub)),
        }
        print(f"  {src:<33} {mean_diff:>25.4f} {max_diff:>10.4f}")

    # Key test: is Claude-adversarial divergence >> GPT-adversarial divergence?
    claude_div = divergence_by_source["adversarial_bedrock_claude"]["mean_abs_diff"]
    gpt_div = divergence_by_source["adversarial_gpt"]["mean_abs_diff"]
    human_div = divergence_by_source["human_peerread"]["mean_abs_diff"]

    print(f"\nSelf-recognition bias test:")
    print(f"  Claude-adversarial divergence: {claude_div:.4f}")
    print(f"  GPT-adversarial divergence:    {gpt_div:.4f}")
    print(f"  Human divergence:              {human_div:.4f}")
    print(f"  Claude/GPT ratio:              {claude_div/max(gpt_div, 1e-9):.3f}")

    if claude_div / max(gpt_div, 1e-9) > 1.5:
        print("  → POTENTIAL self-recognition bias detected (ratio > 1.5)")
    else:
        print("  → No meaningful self-recognition bias (ratio ≈ 1.0)")

    payload = {
        "experiment": "E3b_gemini_crossllm",
        "n_per_group": N_PER_GROUP,
        "divergence_by_source": divergence_by_source,
        "self_recognition_bias_test": {
            "claude_adversarial_mean_abs_diff": claude_div,
            "gpt_adversarial_mean_abs_diff": gpt_div,
            "human_mean_abs_diff": human_div,
            "claude_gpt_ratio": float(claude_div / max(gpt_div, 1e-9)),
            "bias_detected": bool(claude_div / max(gpt_div, 1e-9) > 1.5),
        },
    }
    out = save_result("gemini_crossllm", payload)
    print(f"\nSaved → {out}")
    return payload


if __name__ == "__main__":
    main()
