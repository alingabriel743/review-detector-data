"""E03b — Leave-one-generator/strategy-out protocol (as E03) for non-marker baselines,
on raw and typography-normalized text (markdown markers removed, Unicode dashes/quotes -> ASCII)."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import (MARKER_NAMES, RANDOM_SEED, align_rulebased, grouped_folds, load_corpus, metrics,
                    normalize_typography, save)
from e03_generator_holdout import SCENARIOS
from feature_extractor import extract_markers_rulebased
from models import tuned
from textfeats import stylometric_frame
import pandas as pd

df = load_corpus(); y = df.label.values; g = df.group.values
TXT = {"raw": df.review_text.values, "normalized": np.array([normalize_typography(t) for t in df.review_text])}
FEAT = {("stylometric", "raw"): stylometric_frame(TXT["raw"]).values,
        ("stylometric", "normalized"): stylometric_frame(TXT["normalized"]).values,
        ("rulebased", "raw"): align_rulebased(df).values,
        ("rulebased", "normalized"): pd.DataFrame([extract_markers_rulebased(t) for t in TXT["normalized"]])[MARKER_NAMES].values}


def fit_pred(kind, ver, tr, te):
    if kind == "tfidf":
        T = TXT[ver]
        v = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=50000, ngram_range=(1, 2))
        w = (y[tr] == 0).sum() / (y[tr] == 1).sum()
        m = LogisticRegression(max_iter=5000, C=4.0, class_weight={0: 1, 1: w}).fit(v.fit_transform(T[tr]), y[tr])
        return m.predict_proba(v.transform(T[te]))[:, 1]
    X = FEAT[(kind, ver)]
    m, _ = tuned("XGBoost", X[tr], y[tr], g[tr])
    return m.predict_proba(X[te])[:, 1]


res = {}
human = df[df.label == 0]
for name, held in SCENARIOS.items():
    hg = set(df[df.source.isin(held)].group)
    ai_te = df.index[df.source.isin(held)].values
    ai_tr = df.index[(df.label == 1) & ~df.source.isin(held) & ~df.group.isin(hg)].values
    for kind in ["tfidf", "stylometric", "rulebased"]:
        for ver in ["raw", "normalized"]:
            pa, fpr, auc = [], [], []
            for a, b in grouped_folds(human, 5, RANDOM_SEED):
                h_tr, h_te = human.index[a].values, human.index[b].values
                tr = np.concatenate([h_tr, ai_tr]); te = np.concatenate([h_te, ai_te])
                p = fit_pred(kind, ver, tr, te)
                pa.append(p[len(h_te):] >= .5); fpr.append(float((p[:len(h_te)] >= .5).mean()))
                auc.append(metrics(y[te], p)["auc_roc"])
            res.setdefault(name, {})[f"{kind}|{ver}"] = {"recall_held_out": float(np.mean(pa)), "fpr_held_out_humans": float(np.mean(fpr)),
                                                          "auc_roc": float(np.mean(auc))}
            print(name, kind, ver, {k: round(v, 4) for k, v in res[name][f"{kind}|{ver}"].items()}, flush=True)
save("e03b_logo_baselines", res)
