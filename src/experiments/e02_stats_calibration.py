"""E02 — Statistical comparison, per-subgroup metrics, calibration, thresholds, prevalence.

Uses OOF predictions (E01, repeat 0, every review predicted exactly once) and the
paper-grouped hold-out predictions.
"""

from __future__ import annotations

import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import StratifiedGroupKFold

from common import (AI_SOURCES, FIG, MARKER_NAMES, METRIC_KEYS, OUT, RANDOM_SEED, SOURCE_LABELS,
                    cluster_bootstrap_ci, load_corpus, metrics, save)
from models import FIXED_XGB, base_model

CLFS = ["XGBoost", "RandomForest", "LightGBM", "LogisticRegression"]


# ---------- paired tests ----------
def mcnemar(y, p1, p2, thr=0.5):
    c1 = (p1 >= thr).astype(int) == y
    c2 = (p2 >= thr).astype(int) == y
    b = int((c1 & ~c2).sum()); c = int((~c1 & c2).sum())
    # exact binomial test on discordant pairs
    pval = 1.0 if b + c == 0 else float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"only_first_correct": b, "only_second_correct": c, "p_exact": pval}


def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n); out[j] = t
    return out


def delong(y, p1, p2):
    """Fast DeLong test for two correlated AUCs (Sun & Xu, 2014)."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v01, v10 = [], [], []
    for p in (p1, p2):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(p)
        auc = (tz[pos].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v01.append((tz[pos] - tx) / n)
        v10.append(1 - (tz[neg] - ty) / m)
    s01, s10 = np.cov(np.vstack(v01)), np.cov(np.vstack(v10))
    var = (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / m + (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / n
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return {"auc_1": float(aucs[0]), "auc_2": float(aucs[1]), "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z)))}


def paired_auc_bootstrap(y, p1, p2, groups, n_boot=1000):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(RANDOM_SEED)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(ug))]
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(ug), len(ug))])
        if len(np.unique(y[idx])) < 2:
            continue
        d.append(roc_auc_score(y[idx], p1[idx]) - roc_auc_score(y[idx], p2[idx]))
    d = np.array(d)
    return {"diff_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_two_sided": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))}


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=pvals.get); m = len(keys); out = {}; running = 0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


# ---------- calibration ----------
def ece(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1); idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        s = idx == b
        if s.any():
            e += s.mean() * abs(y[s].mean() - p[s].mean())
    return float(e)


def main():
    df = load_corpus()
    oof = pd.read_csv(OUT / "oof_predictions.csv")
    hold = pd.read_csv(OUT / "holdout_predictions.csv")
    y, g = oof.label.values, oof.group.values
    P = {c: oof[f"{c}_r0"].values for c in CLFS}
    res = {}

    # 1) pairwise tests. (a) Nadeau-Bengio corrected resampled t-test over the 25 grouped CV folds
    #    (accounts for overlapping training sets); (b) exact McNemar + DeLong + manuscript-cluster
    #    bootstrap on the independent grouped hold-out.
    e1 = json.load(open(OUT / "e01_main_cv.json"))
    fm = e1["fold_metrics"]
    n_te = len(df) / 5; n_tr = len(df) - n_te
    hy, hg = hold.label.values, hold.group.values
    tests, mc_p, dl_p, nb_p = {}, {}, {}, {}
    for a, b in itertools.combinations(CLFS, 2):
        k = f"{a} vs {b}"
        out = {}
        for met in ["accuracy", "auc_roc"]:
            d = np.array([x[met] for x in fm[a]]) - np.array([x[met] for x in fm[b]])
            J = len(d); var = d.var(ddof=1) * (1 / J + n_te / n_tr)
            t = d.mean() / np.sqrt(var) if var > 0 else 0.0
            out[f"nb_corrected_t_{met}"] = {"mean_diff": float(d.mean()), "t": float(t),
                                            "p": float(2 * stats.t.sf(abs(t), J - 1))}
        out["holdout_mcnemar"] = mcnemar(hy, hold[a].values, hold[b].values)
        out["holdout_delong"] = delong(hy, hold[a].values, hold[b].values)
        out["holdout_auc_cluster_bootstrap"] = paired_auc_bootstrap(hy, hold[a].values, hold[b].values, hg)
        tests[k] = out
        mc_p[k] = out["holdout_mcnemar"]["p_exact"]; dl_p[k] = out["holdout_delong"]["p"]
        nb_p[k] = out["nb_corrected_t_accuracy"]["p"]
    for d_, key in [(mc_p, ("holdout_mcnemar", "p_holm")), (dl_p, ("holdout_delong", "p_holm")),
                    (nb_p, ("nb_corrected_t_accuracy", "p_holm"))]:
        for k, v in holm(d_).items():
            tests[k][key[0]][key[1]] = v
    res["pairwise_tests"] = tests

    # 2) per-subgroup metrics: all humans + one AI source (OOF, mean over repeats)
    sub = {}
    human = oof.label == 0
    for c in CLFS:
        sub[c] = {}
        for s in AI_SOURCES:
            mask = (human | (oof.source == s)).values
            reps = [metrics(y[mask], oof[f"{c}_r{r}"].values[mask]) for r in range(5)]
            sub[c][s] = {
                "n_ai": int((oof.source == s).sum()), "n_human": int(human.sum()),
                "mean": {k: float(np.mean([m[k] for m in reps])) for k in METRIC_KEYS},
                "repeat0": reps[0],
                "ci_repeat0": cluster_bootstrap_ci(y[mask], P[c][mask], g[mask], n_boot=500),
            }
        # human subgroups (specificity only)
        for s in ["peerread_iclr_2017", "peerread_acl_2017", "peerread_conll_2016"]:
            mask = (oof.source == s).values
            sub[c][s] = {"n": int(mask.sum()),
                         "fpr_mean": float(np.mean([(oof[f"{c}_r{r}"].values[mask] >= .5).mean() for r in range(5)]))}
    res["per_subgroup_oof"] = sub
    # same on the hold-out for XGBoost
    hsub = {}
    for s in AI_SOURCES:
        mask = ((hold.label == 0) | (hold.source == s)).values
        hsub[s] = metrics(hold.label.values[mask], hold.XGBoost.values[mask])
    res["per_subgroup_holdout_xgb"] = hsub

    # 3) calibration on hold-out: raw vs isotonic vs sigmoid (fit on train folds only)
    tr = np.load(OUT / "holdout_train_idx.npy"); te = np.load(OUT / "holdout_test_idx.npy")
    X, Y, G = df[MARKER_NAMES].values, df.label.values, df.group.values
    cal = {}
    curves = {}
    cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_SEED).split(X[tr], Y[tr], G[tr]))
    single = base_model("XGBoost", Y[tr]).set_params(**FIXED_XGB).fit(X[tr], Y[tr])
    preds = {"single model, uncalibrated": single.predict_proba(X[te])[:, 1]}
    # uncalibrated ensemble of the SAME five fold models that the calibrators use
    ens = [base_model("XGBoost", Y[tr][a]).set_params(**FIXED_XGB).fit(X[tr][a], Y[tr][a]) for a, _ in cv]
    preds["5-fold ensemble, uncalibrated"] = np.mean([m.predict_proba(X[te])[:, 1] for m in ens], axis=0)
    for meth in ["isotonic", "sigmoid"]:
        cc = CalibratedClassifierCV(base_model("XGBoost", Y[tr]).set_params(**FIXED_XGB), method=meth, cv=cv)
        cc.fit(X[tr], Y[tr])
        preds[f"5-fold ensemble, {meth}"] = cc.predict_proba(X[te])[:, 1]
    for k, p in preds.items():
        m = metrics(Y[te], p)
        cal[k] = {"ece_10bins": ece(Y[te], p), "brier": m["brier"], "auc_roc": m["auc_roc"],
                  "accuracy": m["accuracy"], "fpr": m["fpr"], "fnr": m["fnr"]}
        fr, mp = calibration_curve(Y[te], p, n_bins=10, strategy="quantile")
        curves[k] = {"mean_pred": mp.tolist(), "frac_pos": fr.tolist()}
    # OOF calibration of the tuned models
    cal["oof_tuned"] = {c: {"ece_10bins": ece(y, P[c]), "brier": metrics(y, P[c])["brier"]} for c in CLFS}
    # confidence bands used in the editor report (max class probability)
    bands = {}
    for k, p in preds.items():
        conf = np.maximum(p, 1 - p); correct = ((p >= .5).astype(int) == Y[te])
        for name, lo, hi in [("High (>0.8)", 0.8, 1.01), ("Medium (0.6-0.8)", 0.6, 0.8), ("Low (<=0.6)", 0, 0.6)]:
            s = (conf > lo) & (conf <= hi) if lo > 0 else conf <= hi
            bands.setdefault(k, {})[name] = {"n": int(s.sum()), "accuracy": float(correct[s].mean()) if s.any() else None}
    cal["confidence_bands"] = bands
    res["calibration_holdout"] = cal
    res["calibration_curves"] = curves

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for k, st in zip(preds, ["o-", "s-", "^-", "d-"]):
        ax[0].plot(curves[k]["mean_pred"], curves[k]["frac_pos"], st, ms=4,
                   label=f"{k} (ECE={cal[k]['ece_10bins']:.3f}, Brier={cal[k]['brier']:.4f})")
    ax[0].set_xlabel("Mean predicted probability (AI-generated)"); ax[0].set_ylabel("Observed fraction AI-generated")
    ax[0].set_title("(a) Reliability diagram (hold-out)"); ax[0].legend(fontsize=7)
    ax[1].hist([preds["5-fold ensemble, isotonic"][Y[te] == 0], preds["5-fold ensemble, isotonic"][Y[te] == 1]], bins=20, label=["Human", "AI-generated"], log=True)
    ax[1].set_xlabel("Calibrated probability (isotonic)"); ax[1].set_ylabel("Count (log)")
    ax[1].set_title("(b) Distribution of predicted probabilities"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "calibration.png", dpi=300); plt.close(fig)

    # 4) thresholds: editor-report rule sensitivity on hold-out
    p = preds["5-fold ensemble, isotonic"]
    mk = df.iloc[te][MARKER_NAMES].values
    grid = []
    for pt in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        for sev in [0.6, 0.7, 0.8]:
            for kmin in [0, 1, 2, 3, 4]:
                flag = (p > pt) & ((mk > sev).sum(1) >= kmin)
                tp = int((flag & (Y[te] == 1)).sum()); fp = int((flag & (Y[te] == 0)).sum())
                grid.append({"prob_thr": pt, "severity_cut": sev, "min_high_markers": kmin,
                             "flag_rate": float(flag.mean()), "recall": tp / max(1, (Y[te] == 1).sum()),
                             "fpr": fp / max(1, (Y[te] == 0).sum()), "precision": tp / max(1, tp + fp)})
    res["threshold_sensitivity_holdout_isotonic"] = grid
    # recall by AI source for the paper's 'Strong' rule (p>0.8 & >=3 markers > 0.7)
    src = df.iloc[te].source.values
    strong = (p > 0.8) & ((mk > 0.7).sum(1) >= 3)
    res["strong_rule_by_source"] = {s: float(strong[src == s].mean()) for s in np.unique(src)}

    # 5) prevalence: PPV etc. from all 5 repeats (mean), CI = manuscript-cluster bootstrap of PPV,
    #    pooling the 5 repeats' OOF predictions within each bootstrap resample
    allp = np.stack([oof[f"XGBoost_r{r}"].values for r in range(5)])
    def se_sp(idx):
        yy = y[idx]; pp = allp[:, idx] >= .5
        se = (pp[:, yy == 1]).mean(); sp = 1 - (pp[:, yy == 0]).mean()
        return se, sp
    se, sp = se_sp(np.arange(len(y)))
    rng = np.random.default_rng(RANDOM_SEED)
    ug, inv = np.unique(g, return_inverse=True); members = [np.where(inv == k)[0] for k in range(len(ug))]
    boots = [se_sp(np.concatenate([members[k] for k in rng.integers(0, len(ug), len(ug))])) for _ in range(1000)]
    prev = {}
    for pi in [0.01, 0.05, 0.10, 0.158, 0.20]:
        ppv = lambda a, b: a * pi / (a * pi + (1 - b) * (1 - pi))
        pb = [ppv(a, b) for a, b in boots]
        prev[str(pi)] = {"ppv": ppv(se, sp), "ppv_ci95": [float(np.percentile(pb, 2.5)), float(np.percentile(pb, 97.5))],
                         "npv": sp * (1 - pi) / (sp * (1 - pi) + (1 - se) * pi),
                         "false_alerts_per_1000_reviews": 1000 * (1 - pi) * (1 - sp),
                         "false_alerts_per_1000_human_reviews": 1000 * (1 - sp),
                         "missed_per_1000_reviews": 1000 * pi * (1 - se)}
    res["prevalence_xgb_oof_5repeats"] = {"sensitivity": float(se), "specificity": float(sp),
                                          "sensitivity_ci95": [float(np.percentile([b[0] for b in boots], q)) for q in (2.5, 97.5)],
                                          "specificity_ci95": [float(np.percentile([b[1] for b in boots], q)) for q in (2.5, 97.5)],
                                          "by_prevalence": prev}
    save("e02_stats_calibration", res)


if __name__ == "__main__":
    main()
