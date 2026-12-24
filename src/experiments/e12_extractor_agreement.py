"""E12 — Agreement between marker extractors (no new API calls).

Claude Sonnet 4.6 (LLM-based) vs the deterministic rule-based extractor on all reviews of the
corpus (independent LLM re-scoring: see E13):
ICC(2,1) and ICC(3,1), Pearson, Spearman, mean absolute difference, per marker.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import DATA, MARKER_NAMES, align_rulebased, load_corpus, save


def icc(x, y):
    """ICC(2,1) absolute agreement and ICC(3,1) consistency for two raters (Shrout & Fleiss)."""
    Y = np.column_stack([x, y]); n, k = Y.shape
    gm = Y.mean(); ms_r = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1)
    ms_c = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum()
    ms_e = sse / ((n - 1) * (k - 1))
    icc2 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n)
    icc3 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e)
    return float(icc2), float(icc3)


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    out = {}
    for m in MARKER_NAMES:
        x, y = a[m].values.astype(float), b[m].values.astype(float)
        ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]
        i2, i3 = icc(x, y)
        out[m] = {"n": int(ok.sum()), "icc2_1": i2, "icc3_1": i3, "pearson": float(stats.pearsonr(x, y)[0]),
                  "spearman": float(stats.spearmanr(x, y)[0]), "mean_abs_diff": float(np.abs(x - y).mean())}
    return out


def main():
    # NOTE: data/features_gemini_crossllm.csv (earlier Gemini re-extraction) is NOT used: 284/300
    # rows are all-zero fallback vectors from failed API/JSON parses. Independent LLM re-scoring
    # is done in E13 (CLI-based, validated parses).
    res = {}
    # pairwise agreement on the AI/human decision (XGBoost trained on Claude features)
    df = load_corpus()
    rb = align_rulebased(df)
    res["claude_vs_rulebased_all_unique"] = compare(df[MARKER_NAMES], rb)
    print({m: round(v["pearson"], 3) for m, v in res["claude_vs_rulebased_all_unique"].items()})
    save("e12_extractor_agreement", res)


if __name__ == "__main__":
    main()
