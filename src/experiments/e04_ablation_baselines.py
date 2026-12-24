"""E04 — Marker ablation and conventional baselines on identical manuscript-grouped folds.

Ablation (XGBoost, modal E01 configuration): all 8 markers, leave-one-marker-out (x8),
single marker (x8), top-2/top-4 markers selected INSIDE each training fold (by single-marker
AUC on the training part), markers + log length.
Baselines: length only (LR), stylometric (41 features) + XGBoost, TF-IDF word 1-2-grams + LR,
TF-IDF char 3-5-grams + LR, rule-based markers + XGBoost (all on raw and on
typography-normalized text), GPT-2 log-perplexity/log-rank + LR.
Cost: feature-extraction and classifier latency reported separately.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (AI_SOURCES, MARKER_NAMES, OUT, RANDOM_SEED, align_rulebased, grouped_folds,
                    load_corpus, metrics, normalize_typography, save)
from feature_extractor import extract_markers_rulebased
from models import FIXED_XGB, base_model
from textfeats import gpt2_scores, stylometric_frame

KEYS = ["accuracy", "precision", "recall", "f1", "auc_roc", "fpr", "fnr"]


def cv_eval(make, Xfun, df, folds, select=None):
    y = df.label.values
    p = np.zeros(len(df)); fm = []; t_inf = 0.0; chosen = []
    for a, b in folds:
        cols = select(a) if select else None
        if cols is not None:
            chosen.append(cols)
        m = make(y[a])
        m.fit(Xfun(a, cols), y[a])
        t = time.perf_counter(); p[b] = m.predict_proba(Xfun(b, cols))[:, 1]; t_inf += time.perf_counter() - t
        fm.append(metrics(y[b], p[b]))
    pooled = metrics(y, p)
    per_src = {s: float((p[(df.source == s).values] >= .5).mean()) for s in AI_SOURCES}
    out = {"pooled": {k: pooled[k] for k in KEYS}, "fold_sd": {k: float(np.std([f[k] for f in fm], ddof=1)) for k in KEYS},
           "recall_by_ai_source": per_src, "classifier_ms_per_review": 1000 * t_inf / len(df)}
    if chosen:
        out["selected_per_fold"] = chosen
    return out, p


def xgb(y):
    return base_model("XGBoost", y).set_params(**FIXED_XGB)


def lr(y):
    w = float((y == 0).sum()) / max(1, int((y == 1).sum()))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight={0: 1, 1: w}))


class TextLR:
    def __init__(self, texts, **tf):
        self.texts = np.asarray(texts, dtype=object); self.tf = tf

    def __call__(self, y):
        outer = self
        w = float((y == 0).sum()) / max(1, int((y == 1).sum()))

        class M:
            def fit(self, idx, yy):
                self.v = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=50000, **outer.tf)
                self.m = LogisticRegression(max_iter=5000, C=4.0, class_weight={0: 1, 1: w})
                self.m.fit(self.v.fit_transform(outer.texts[idx]), yy); return self

            def predict_proba(self, idx):
                return self.m.predict_proba(self.v.transform(outer.texts[idx]))
        return M()


def timed(fn, texts):
    t = time.perf_counter(); out = fn(texts); return out, 1000 * (time.perf_counter() - t) / len(texts)


def main():
    df = load_corpus()
    y = df.label.values
    folds = grouped_folds(df, 5, RANDOM_SEED)
    res = {"ablation": {}, "baselines": {}}
    M = df[MARKER_NAMES].values

    def run_markers(cols, name):
        idx = [MARKER_NAMES.index(c) for c in cols]
        r, _ = cv_eval(xgb, lambda ii, _c: M[ii][:, idx], df, folds)
        res["ablation"][name] = {"features": cols, **r}
        print(name, {k: round(v, 4) for k, v in r["pooled"].items()}, flush=True)

    run_markers(MARKER_NAMES, "All 8 markers")
    for m in MARKER_NAMES:
        run_markers([c for c in MARKER_NAMES if c != m], f"Without {m}")
    for m in MARKER_NAMES:
        run_markers([m], f"Only {m}")
    for k in (2, 4):
        def sel(a, k=k):
            aucs = {j: roc_auc_score(y[a], M[a][:, j]) for j in range(8)}
            sep = {j: max(v, 1 - v) for j, v in aucs.items()}  # direction-free separability
            return sorted(sep, key=sep.get, reverse=True)[:k]
        r, _ = cv_eval(xgb, lambda ii, c: M[ii][:, c], df, folds, select=sel)
        r["selected_per_fold"] = [[MARKER_NAMES[j] for j in c] for c in r["selected_per_fold"]]
        res["ablation"][f"Top-{k} markers by univariate AUC (selected within training folds)"] = {"features": f"top-{k}", **r}
        print(f"top-{k}", {kk: round(v, 4) for kk, v in r["pooled"].items()}, r["selected_per_fold"][0], flush=True)

    for k in (2, 4):
        def sel_gain(a, k=k):
            g = xgb(y[a]).fit(M[a], y[a]).get_booster().get_score(importance_type="gain")
            g = {int(key[1:]): v for key, v in g.items()}
            return sorted(g, key=g.get, reverse=True)[:k]
        r, _ = cv_eval(xgb, lambda ii, c: M[ii][:, c], df, folds, select=sel_gain)
        r["selected_per_fold"] = [[MARKER_NAMES[j] for j in c] for c in r["selected_per_fold"]]
        res["ablation"][f"Top-{k} markers by XGBoost gain (selected within training folds)"] = {"features": f"top-{k}-gain", **r}
        print(f"top-{k} gain", {kk: round(v, 4) for kk, v in r["pooled"].items()}, r["selected_per_fold"][0], flush=True)

    L = np.log1p(df.n_words.values)[:, None]
    r, _ = cv_eval(xgb, lambda ii, _c: np.hstack([M[ii], L[ii]]), df, folds); res["ablation"]["8 markers + log length"] = r
    r, _ = cv_eval(lr, lambda ii, _c: L[ii], df, folds); res["baselines"]["Length only (LR)"] = r

    texts = {"raw": df.review_text.tolist(), "normalized": [normalize_typography(t) for t in df.review_text]}
    for ver, T in texts.items():
        S, ms = timed(lambda t: stylometric_frame(t).values, T)
        r, _ = cv_eval(xgb, lambda ii, _c: S[ii], df, folds); r["feature_ms_per_review"] = ms
        res["baselines"][f"Stylometric (41 features) + XGBoost [{ver}]"] = r
        R, ms = timed(lambda t: pd.DataFrame([extract_markers_rulebased(x) for x in t])[MARKER_NAMES].values, T)
        r, _ = cv_eval(xgb, lambda ii, _c: R[ii], df, folds); r["feature_ms_per_review"] = ms
        res["baselines"][f"Rule-based markers + XGBoost [{ver}]"] = r
        for name, tf in [("TF-IDF word 1-2-grams + LR", dict(ngram_range=(1, 2))),
                         ("TF-IDF char 3-5-grams + LR", dict(analyzer="char_wb", ngram_range=(3, 5)))]:
            r, _ = cv_eval(TextLR(T, **tf), lambda ii, _c: ii, df, folds)
            r["feature_ms_per_review"] = 0.0  # vectorization is included in classifier_ms_per_review
            res["baselines"][f"{name} [{ver}]"] = r
    # check that rule-based features on raw text equal the cached ones used elsewhere
    res["rulebased_cache_max_abs_diff"] = float(np.abs(align_rulebased(df).values -
                                                       pd.DataFrame([extract_markers_rulebased(x) for x in texts["raw"]])[MARKER_NAMES].values).max())

    G, ms = timed(gpt2_scores, texts["raw"])
    G.to_csv(OUT / "gpt2_scores.csv", index=False)
    Gv = G.values
    r, _ = cv_eval(lr, lambda ii, _c: Gv[ii], df, folds); r["feature_ms_per_review"] = ms
    res["baselines"]["GPT-2 perplexity + log-rank (LR)"] = r

    for k, v in res["baselines"].items():
        print(k, {kk: round(vv, 4) for kk, vv in v["pooled"].items()}, flush=True)
    save("e04_ablation_baselines", res)


if __name__ == "__main__":
    main()
