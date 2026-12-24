"""E06 — Length controls (re-run on de-duplicated, grouped data) and truncation analysis.

Length: length-only baseline, markers + length, overlapping-length window, 1:1 nearest
neighbour matching on log word count (with balance diagnostics), extreme groups.
Truncation: OOF errors by whether the review exceeded 3,000 characters; rule-based
markers computed on the first 3,000 characters vs the full text, same folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from common import MARKER_NAMES, OUT, RANDOM_SEED, grouped_folds, load_corpus, metrics, save
from feature_extractor import extract_markers_rulebased
from models import FIXED_XGB, base_model

KEYS = ["accuracy", "auc_roc", "f1", "fpr", "fnr"]


def cv(df, cols_fn, model="xgb"):
    from sklearn.linear_model import LogisticRegression
    y = df.label.values; p = np.zeros(len(df)); X = cols_fn(df)
    for a, b in grouped_folds(df, 5, RANDOM_SEED):
        if model == "lr":
            from e04_ablation_baselines import lr as lr_pipeline  # identical to the E04 length baseline
            m = lr_pipeline(y[a]).fit(X[a], y[a])
        else:
            m = base_model("XGBoost", y[a]).set_params(**FIXED_XGB).fit(X[a], y[a])
        p[b] = m.predict_proba(X[b])[:, 1]
    m = metrics(y, p)
    return {k: m[k] for k in KEYS} | {"n": len(df), "n_human": int((y == 0).sum()), "n_ai": int((y == 1).sum())}, p


def smd(a, b):
    return float((a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2))


def main():
    df = load_corpus()
    df["logw"] = np.log(df.n_words)
    df["log1pw"] = np.log1p(df.n_words)  # same transform as the length baselines in E04
    mk = lambda d: d[MARKER_NAMES].values
    res = {"length_stats": df.groupby("label").n_words.describe().to_dict(orient="index")}

    res["markers_only"], _ = cv(df, mk)
    res["markers_plus_log_length"], _ = cv(df, lambda d: np.hstack([mk(d), d[["log1pw"]].values]))
    res["length_only"], _ = cv(df, lambda d: d[["log1pw"]].values, model="lr")

    h, a = df[df.label == 0], df[df.label == 1]
    lo, hi = a.n_words.quantile(0.05), h.n_words.quantile(0.95)
    ov = df[(df.n_words >= lo) & (df.n_words <= hi)].reset_index(drop=True)
    res["overlap_window"] = {"words": [float(lo), float(hi)], **cv(ov, mk)[0]}

    # 1:1 nearest-neighbour matching without replacement on log word count, caliper 0.1:
    # every human review within the caliper is a candidate (closest unused one is taken)
    rng = np.random.default_rng(RANDOM_SEED)
    order = rng.permutation(a.index.values)
    avail = np.ones(len(h), bool); hv = h.logw.values; pairs = []
    tree = cKDTree(hv[:, None])
    for i in order:
        x = df.at[i, "logw"]
        cand = [j for j in tree.query_ball_point([x], r=0.1) if avail[j]]
        if cand:
            jj = min(cand, key=lambda j: abs(hv[j] - x))
            avail[jj] = False; pairs.append((i, h.index[jj]))
    ai_idx, hu_idx = zip(*pairs)
    mt = df.loc[list(ai_idx) + list(hu_idx)].reset_index(drop=True)
    res["nn_matched"] = {"caliper_logw": 0.1, "pairs": len(pairs),
                         "smd_logw_before": smd(a.logw, h.logw), "smd_logw_after": smd(df.loc[list(ai_idx)].logw, df.loc[list(hu_idx)].logw),
                         "median_words_ai": float(df.loc[list(ai_idx)].n_words.median()),
                         "median_words_human": float(df.loc[list(hu_idx)].n_words.median()),
                         "by_source": mt[mt.label == 1].source.value_counts().to_dict(), **cv(mt, mk)[0]}

    # extreme groups: 300 longest human reviews vs the 100 shortest reviews of EACH AI source
    # (stratified, so that the test is not dominated by one generator); trained on all other manuscripts
    lh = h.nlargest(300, "n_words")
    sa = pd.concat([a[a.source == s_].nsmallest(100, "n_words") for s_ in a.source.unique()])
    test = pd.concat([lh, sa]); tg = set(test.group)
    tr = df[~df.group.isin(tg)]
    m = base_model("XGBoost", tr.label.values).set_params(**FIXED_XGB).fit(mk(tr), tr.label.values)
    pe = m.predict_proba(mk(test))[:, 1]
    res["extreme_groups"] = {"human_words": [int(lh.n_words.min()), int(lh.n_words.max())],
                             "ai_words": [int(sa.n_words.min()), int(sa.n_words.max())],
                             "ai_words_by_source": {s_: [int(v.n_words.min()), int(v.n_words.max())] for s_, v in sa.groupby("source")},
                             "recall_by_source": {s_: float((pe[len(lh):][sa.source.values == s_] >= .5).mean()) for s_ in sa.source.unique()},
                             **{kk: v for kk, v in metrics(test.label.values, pe).items() if kk in KEYS + ["n"]}}

    # truncation
    oof = pd.read_csv(OUT / "oof_predictions.csv")
    wrong = ((oof.XGBoost_r0 >= .5).astype(int) != oof.label)
    tab = df.assign(wrong=wrong.values).groupby(["source", "truncated"]).wrong.agg(["size", "sum", "mean"])
    res["truncation_by_source"] = {f"{s}|{'>3000' if t else '<=3000'}": {"n": int(r["size"]), "errors": int(r["sum"]), "error_rate": float(r["mean"])}
                                   for (s, t), r in tab.iterrows()}
    res["share_truncated_by_source"] = df.groupby("source").truncated.mean().to_dict()
    full = pd.DataFrame([extract_markers_rulebased(t) for t in df.review_text])[MARKER_NAMES]
    pref = pd.DataFrame([extract_markers_rulebased(t[:3000]) for t in df.review_text])[MARKER_NAMES]
    res["rulebased_full_text"], pf = cv(df, lambda d: full.values)
    res["rulebased_first_3000_chars"], pp = cv(df, lambda d: pref.values)
    res["rulebased_prediction_agreement_full_vs_3000"] = float(((pf >= .5) == (pp >= .5)).mean())
    tr_m = df.truncated.values
    res["rulebased_marker_change_truncated_reviews"] = (pref[tr_m] - full[tr_m]).abs().mean().to_dict()
    for kk in ["markers_only", "markers_plus_log_length", "length_only", "overlap_window", "nn_matched",
               "extreme_groups", "rulebased_full_text", "rulebased_first_3000_chars"]:
        print(kk, {x: (round(v, 4) if isinstance(v, float) else v) for x, v in res[kk].items() if x in KEYS + ["n", "pairs"]})
    save("e06_length_truncation", res)


if __name__ == "__main__":
    main()
