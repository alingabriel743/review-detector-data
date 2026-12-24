"""Shared utilities for the experiments.

All experiments run on the de-duplicated corpus with paper-grouped splits:
- PeerRead ICLR 2017 files list each review twice (plus a few repeated
  template comments), so exact-text duplicates are removed before any split.
- Every split keeps all reviews of the same manuscript on the same side
  (group = source family + paper_id).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from config import MARKER_NAMES, RANDOM_SEED  # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "outputs" / "experiments"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

AI_SOURCES = ["genreview_ai_neutral", "adversarial_bedrock_claude", "adversarial_gpt"]
SOURCE_LABELS = {
    "peerread_iclr_2017": "Human (ICLR 2017)",
    "peerread_acl_2017": "Human (ACL 2017)",
    "peerread_conll_2016": "Human (CoNLL 2016)",
    "genreview_ai_neutral": "AI neutral (GPT-4o)",
    "adversarial_bedrock_claude": "AI adversarial (Claude Sonnet 4.6)",
    "adversarial_gpt": "AI adversarial (GPT 5.4)",
}


def group_key(source: str, paper_id) -> str:
    # AI subsets share OpenReview forum IDs, so they form one namespace;
    # PeerRead IDs are numeric and only unique within a venue.
    if source in AI_SOURCES:
        return f"openreview:{paper_id}"
    return f"{source}:{paper_id}"


def review_types() -> pd.DataFrame:
    """PeerRead entry type per unique text (official = carries a reviewer RECOMMENDATION
    in at least one copy and is not a meta-review); built from the PeerRead JSON files."""
    return pd.read_csv(DATA / "peerread_review_type.csv").set_index("review_text")


def load_corpus(path: Path | str | None = None, dedup: bool = True, official_only: bool = True) -> pd.DataFrame:
    """Load the 7,772-row feature cache; drop exact duplicates and (by default) keep only
    official PeerRead peer reviews on the human side (removes PC decisions, author
    responses, public comments and pre-review questions)."""
    path = Path(path) if path else DATA / "features_cache.csv"
    df = pd.read_csv(path)
    df["review_text"] = df["review_text"].astype(str)
    df["_t"] = df["review_text"].str.strip()
    if dedup:
        df = df.drop_duplicates("_t").reset_index(drop=True)
    if official_only:
        rt = review_types()
        off = df["_t"].map(rt["official"]).fillna(False).astype(bool)
        df = df[(df.label == 1) | off].reset_index(drop=True)
    df["group"] = [group_key(s, p) for s, p in zip(df.source, df.paper_id)]
    df["n_words"] = df["review_text"].str.split().str.len()
    df["n_chars"] = df["review_text"].str.len()
    df["truncated"] = df["n_chars"] > 3000
    return df.drop(columns="_t")


_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")
_QUOTES = {ord("\u2018"): "'", ord("\u2019"): "'", ord("\u201c"): '"', ord("\u201d"): '"', ord("\u2026"): "...", ord("\u00a0"): " "}


def normalize_typography(text: str) -> str:
    """Remove pure typographic/markup artifacts while keeping wording and line structure:
    markdown heading/bold/italic markers removed, Unicode dashes/quotes/ellipsis -> ASCII, NFKC."""
    import re
    import unicodedata
    t = unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES)
    t = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", t)
    t = re.sub(r"(\*\*|__)(.+?)\1", r"\2", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", t)
    return t


def align_rulebased(corpus: pd.DataFrame) -> pd.DataFrame:
    """Return rule-based marker scores aligned row-by-row with `corpus`."""
    rb = pd.read_csv(DATA / "features_cache_rulebased.csv")
    rb["_t"] = rb["review_text"].astype(str).str.strip()
    rb = rb.drop_duplicates("_t").set_index("_t")
    keys = corpus["review_text"].str.strip()
    out = rb.loc[keys, MARKER_NAMES].reset_index(drop=True)
    out.index = corpus.index
    return out


def grouped_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = RANDOM_SEED):
    sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sgk.split(df, df["label"], groups=df["group"]))


def grouped_holdout(df: pd.DataFrame, seed: int = RANDOM_SEED):
    """~70/30 paper-grouped stratified hold-out (3 of 10 grouped folds as test)."""
    folds = grouped_folds(df, n_splits=10, seed=seed)
    test_idx = np.concatenate([folds[i][1] for i in range(3)])
    train_idx = np.setdiff1d(np.arange(len(df)), test_idx)
    return train_idx, test_idx


def metrics(y, p, thr: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, yh),
        "precision": precision_score(y, yh, zero_division=0),
        "recall": recall_score(y, yh, zero_division=0),
        "f1": f1_score(y, yh, zero_division=0),
        "fpr": fp / max(1, fp + tn),
        "fnr": fn / max(1, fn + tp),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if len(np.unique(y)) == 2:
        out["auc_roc"] = roc_auc_score(y, p)
        out["brier"] = brier_score_loss(y, np.clip(p, 0, 1))
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


METRIC_KEYS = ["accuracy", "precision", "recall", "f1", "auc_roc", "fpr", "fnr"]


def cluster_bootstrap_ci(y, p, groups, fn=metrics, n_boot: int = 1000, seed: int = RANDOM_SEED,
                         keys=METRIC_KEYS, thr: float = 0.5) -> dict:
    """95% percentile CIs resampling manuscripts (groups) with replacement."""
    y = np.asarray(y); p = np.asarray(p); groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ug))]
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[g] for g in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        m = fn(y[idx], p[idx], thr)
        for k in keys:
            if k in m:
                vals[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items() if v}


def save(name: str, payload) -> Path:
    path = OUT / f"{name}.json"
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=_default)
    print(f"saved {path}")
    return path


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)
