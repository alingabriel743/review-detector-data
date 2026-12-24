"""E03 — Leave-one-generator-out (LOGO) and cross-strategy evaluation.

For each AI source S: train on human (training manuscripts) + the other AI sources,
test on held-out human manuscripts + ALL reviews of S. Manuscripts of S are also
removed from training (AI sources share OpenReview IDs). Repeated over the five
grouped hold-out partitions of human data.
Also: (i) neutral-only training -> adversarial test (strategy shift),
(holding out the neutral subset is equivalent to adversarial-only training),
(ii) adversarial reviews whose marker profile lies inside the human range
("non-extreme" adversarial cases).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import AI_SOURCES, MARKER_NAMES, RANDOM_SEED, grouped_folds, load_corpus, metrics, save
from models import tuned

SCENARIOS = {
    "hold_out_neutral_gpt4o": ["genreview_ai_neutral"],
    "hold_out_adv_claude": ["adversarial_bedrock_claude"],
    "hold_out_adv_gpt54": ["adversarial_gpt"],
    "train_neutral_only_test_both_adversarial": ["adversarial_bedrock_claude", "adversarial_gpt"],
}


def run(df, held: list[str], clf: str, seed: int):
    """Train on human (4/5 of manuscripts) + remaining AI sources; test on held-out humans +
    all reviews of the held-out source. All classifiers tuned with nested grouped CV.
    Prevalence-invariant metrics (recall on the held-out source, FPR, AUC) are primary; the
    held-out-source recall CI is a manuscript-cluster bootstrap over the pooled predictions."""
    X, y, g = df[MARKER_NAMES].values, df.label.values, df.group.values
    human = df[df.label == 0]
    held_groups = set(df[df.source.isin(held)].group)
    ai_te = df.index[df.source.isin(held)].values
    ai_tr = df.index[(df.label == 1) & ~df.source.isin(held) & ~df.group.isin(held_groups)].values
    p_ai = np.zeros((5, len(ai_te))); p_h = np.zeros(len(human)); fprs, aucs = [], []
    for k, (a, b) in enumerate(grouped_folds(human, 5, seed)):
        h_tr, h_te = human.index[a].values, human.index[b].values
        tr = np.concatenate([h_tr, ai_tr])
        m, _ = tuned(clf, X[tr], y[tr], g[tr])
        p_ai[k] = m.predict_proba(X[ai_te])[:, 1]
        ph = m.predict_proba(X[h_te])[:, 1]; p_h[b] = ph
        fprs.append(float((ph >= .5).mean()))
        mm = metrics(np.r_[np.zeros(len(h_te)), np.ones(len(ai_te))], np.r_[ph, p_ai[k]])
        aucs.append(mm["auc_roc"])
    pa = p_ai.mean(0)  # each held-out AI review scored by 5 models; average
    rec = float((p_ai >= .5).mean())
    gg = g[ai_te]; ug, inv = np.unique(gg, return_inverse=True)
    rng = np.random.default_rng(RANDOM_SEED); bs = []
    for _ in range(1000):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([np.where(inv == j)[0] for j in pick])
        bs.append((p_ai[:, idx] >= .5).mean())
    return {"recall_held_out": rec, "recall_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "fpr_held_out_humans": float(np.mean(fprs)), "auc_roc": float(np.mean(aucs)), "auc_sd": float(np.std(aucs, ddof=1)),
            "n_test_ai": int(len(ai_te)), "n_train_ai": int(len(ai_tr)), "n_human": int(len(human))}


def main():
    df = load_corpus()
    res = {}
    for name, held in SCENARIOS.items():
        res[name] = {}
        sub = df
        for clf in ["XGBoost", "RandomForest", "LightGBM", "LogisticRegression"]:
            res[name][clf] = run(sub, held, clf, RANDOM_SEED)
            print(name, clf, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name][clf].items()})

    # non-extreme cases: human 10th-90th percentile band computed on the TRAINING humans of each
    # E01 fold (repeat 0), applied to that fold's test reviews; counts reported, not only rates
    from common import OUT
    oof = pd.read_csv(OUT / "oof_predictions.csv")
    n_out = np.zeros(len(df), int)
    for a, b in grouped_folds(df, 5, RANDOM_SEED):
        trh = df.iloc[a][df.label.values[a] == 0][MARKER_NAMES]
        lo, hi = trh.quantile(0.10).values, trh.quantile(0.90).values
        M = df.iloc[b][MARKER_NAMES].values
        n_out[b] = ((M < lo) | (M > hi)).sum(1)
    pred = oof.XGBoost_r0.values >= .5
    ne = {}
    for s_ in AI_SOURCES + ["human"]:
        m = (df.label == 0).values if s_ == "human" else (df.source == s_).values
        ne[s_] = {int(k): {"n": int((m & (n_out == k)).sum()), "n_flagged_ai": int((pred & m & (n_out == k)).sum())}
                  for k in range(9) if (m & (n_out == k)).any()}
    res["non_extreme_adversarial"] = ne
    save("e03_generator_holdout", res)


if __name__ == "__main__":
    main()
