"""E14 — Editor-report rule: original heuristic vs data-derived, two-sided marker atypicality.

Original rule (Section 3.7): marker severity High if score > 0.7; 'Strong' if P(AI) > 0.8 and
>= 3 High markers. This cannot fire for adversarial reviews, whose markers are deliberately low.
Selected rule: a marker is 'atypical' if it lies outside the central 90% (5th-95th percentile)
of HUMAN reviews in the TRAINING split (in either direction); thresholds are chosen on
training data only and evaluated on the paper-grouped hold-out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold

from common import MARKER_NAMES, OUT, RANDOM_SEED, load_corpus, save
from models import FIXED_XGB, base_model


def main():
    df = load_corpus()
    tr = np.load(OUT / "holdout_train_idx.npy"); te = np.load(OUT / "holdout_test_idx.npy")
    X, y, g = df[MARKER_NAMES].values, df.label.values, df.group.values
    cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_SEED).split(X[tr], y[tr], g[tr]))
    cal = CalibratedClassifierCV(base_model("XGBoost", y[tr]).set_params(**FIXED_XGB), method="isotonic", cv=cv).fit(X[tr], y[tr])
    p = cal.predict_proba(X[te])[:, 1]
    # out-of-fold calibrated probabilities on the training split (for threshold selection)
    p_tr = np.zeros(len(tr))
    for a, b in cv:
        inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=RANDOM_SEED).split(X[tr][a], y[tr][a], g[tr][a]))
        c = CalibratedClassifierCV(base_model("XGBoost", y[tr][a]).set_params(**FIXED_XGB), method="isotonic", cv=inner)
        p_tr[b] = c.fit(X[tr][a], y[tr][a]).predict_proba(X[tr][b])[:, 1]

    hum = df.iloc[tr][df.label.values[tr] == 0][MARKER_NAMES]
    lo, hi = hum.quantile(0.05), hum.quantile(0.95)
    atyp = lambda M: ((M < lo.values) | (M > hi.values)).sum(1)
    high = lambda M: (M > 0.7).sum(1)
    A_te, A_tr = atyp(X[te]), atyp(X[tr])

    def evaluate(flag, yy, src):
        tp = int((flag & (yy == 1)).sum()); fp = int((flag & (yy == 0)).sum())
        return {"flag_rate": float(flag.mean()), "recall": tp / max(1, (yy == 1).sum()), "fpr": fp / max(1, (yy == 0).sum()),
                "precision": tp / max(1, tp + fp),
                "recall_by_source": {s: float(flag[src == s].mean()) for s in np.unique(src[yy == 1])}}

    src_te, src_tr = df.source.values[te], df.source.values[tr]
    res = {"human_reference_band": {"p05": lo.to_dict(), "p95": hi.to_dict()}}
    res["original_rule_strong"] = evaluate((p > 0.8) & (high(X[te]) >= 3), y[te], src_te)
    res["original_rule_moderate_or_strong"] = evaluate((p > 0.6) & (high(X[te]) >= 2), y[te], src_te)

    # choose k (min atypical markers) and probability threshold on TRAINING OOF predictions:
    # maximize recall subject to FPR <= 1% on training humans
    grid = []
    for pt in [0.5, 0.6, 0.7, 0.8, 0.9]:
        for k in range(0, 6):
            e = evaluate((p_tr > pt) & (A_tr >= k), y[tr], src_tr); grid.append({"prob_thr": pt, "k": k, **{kk: e[kk] for kk in ["recall", "fpr", "precision", "flag_rate"]}})
    G = pd.DataFrame(grid)
    ok = G[G.fpr <= 0.01].sort_values(["recall", "prob_thr", "k"], ascending=[False, False, False])
    best = ok.iloc[0].to_dict()
    okk = ok[ok.k >= 1]
    best_gated = okk.iloc[0].to_dict() if len(okk) else None
    res["selected_marker_gated_on_train"] = best_gated
    if best_gated:
        res["marker_gated_rule_holdout"] = evaluate((p > best_gated["prob_thr"]) & (A_te >= best_gated["k"]), y[te], src_te)
    res["selection_grid_train_oof"] = grid
    res["selected_on_train"] = best
    res["selected_rule_strong_holdout"] = evaluate((p > best["prob_thr"]) & (A_te >= best["k"]), y[te], src_te)
    res["atypical_marker_count_by_source_holdout"] = pd.Series(A_te).groupby(src_te).describe()[["mean", "50%", "min", "max"]].to_dict(orient="index")
    for k in ["original_rule_strong", "selected_rule_strong_holdout", "marker_gated_rule_holdout"]:
        if k not in res:
            continue
        print(k, {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in res[k].items()})
    print("selected", best)
    save("e14_editor_rule", res)


if __name__ == "__main__":
    main()
