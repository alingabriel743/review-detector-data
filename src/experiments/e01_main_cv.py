"""E01 — Main evaluation on the de-duplicated, paper-grouped corpus.

(a) Duplicate audit of the original 7,772-row corpus and original split.
(b) 5 x 5 repeated paper-grouped stratified CV with nested grid search for the
    four classifiers; out-of-fold (OOF) probabilities are saved for E02/E03.
(c) A paper-grouped ~70/30 hold-out (tuned on train only) that replaces the
    original random split for confusion matrices, SHAP, calibration and retrieval.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import (MARKER_NAMES, METRIC_KEYS, OUT, RANDOM_SEED, cluster_bootstrap_ci,
                    grouped_folds, grouped_holdout, load_corpus, metrics, review_types, save)
from models import GRIDS, predict, tuned

N_REPEATS = 5
SEEDS = [RANDOM_SEED + r for r in range(N_REPEATS)]
CLFS = list(GRIDS)


def duplicate_audit() -> dict:
    full = load_corpus(dedup=False, official_only=False)
    t = full.review_text.str.strip()
    tr, te = train_test_split(full, test_size=0.3, stratify=full.label, random_state=RANDOM_SEED)
    in_train = te.review_text.str.strip().isin(set(tr.review_text.str.strip()))
    rt = review_types()
    uh = full.assign(t=t).drop_duplicates("t")
    uh = uh[uh.label == 0]
    types = {}
    for txt, src in zip(uh.t, uh.source):
        r = rt.loc[txt]
        if r["official"]:
            k = "official review"
        elif "final decision" in str(r["title"]):
            k = "programme-committee decision (meta-review)"
        elif str(r["who"]).startswith("(anonymous)"):
            k = "reviewer pre-review question/comment"
        elif str(r["who"]).startswith("ICLR"):
            k = "committee note"
        else:
            k = "author response / public comment"
        types[f"{src}|{k}"] = types.get(f"{src}|{k}", 0) + 1
    return {
        "unique_human_texts_by_type": types,
        "rows": len(full),
        "unique_texts": int(t.nunique()),
        "duplicate_rows_removed": int(len(full) - t.nunique()),
        "rows_by_source_before": full.source.value_counts().to_dict(),
        "unique_by_source": full.assign(t=t).drop_duplicates("t").source.value_counts().to_dict(),
        "max_copies_of_one_text": int(t.value_counts().max()),
        "duplicate_groups_with_conflicting_labels": int((full.assign(t=t)[t.duplicated(keep=False)]
                                                          .groupby("t").label.nunique() > 1).sum()),
        "original_split_test_rows": len(te),
        "original_split_test_rows_with_exact_copy_in_train": int(in_train.sum()),
        "original_split_human_test_rows": int((te.label == 0).sum()),
        "original_split_human_test_rows_with_copy_in_train": int((in_train & (te.label == 0)).sum()),
    }


def main():
    t0 = time.time()
    audit = duplicate_audit()
    print(audit)
    df = load_corpus()
    X, y, g = df[MARKER_NAMES].values, df.label.values, df.group.values
    print(f"de-duplicated corpus: {len(df)} reviews, {df.group.nunique()} manuscripts, "
          f"{(y == 0).sum()} human / {(y == 1).sum()} AI")

    oof = {c: np.zeros((N_REPEATS, len(df))) for c in CLFS}
    fold_metrics = {c: [] for c in CLFS}
    params = {c: [] for c in CLFS}
    for r, seed in enumerate(SEEDS):
        for k, (a, b) in enumerate(grouped_folds(df, 5, seed)):
            assert not set(g[a]) & set(g[b])
            for c in CLFS:
                m, bp = tuned(c, X[a], y[a], g[a])
                p = predict(m, X[b])
                oof[c][r, b] = p
                fold_metrics[c].append(metrics(y[b], p))
                params[c].append(bp)
            print(f"repeat {r} fold {k} done ({time.time() - t0:.0f}s)")

    cv = {}
    for c in CLFS:
        per_repeat = [metrics(y, oof[c][r]) for r in range(N_REPEATS)]
        fm = pd.DataFrame(fold_metrics[c])
        cv[c] = {
            "pooled_oof_mean_over_repeats": {k: float(np.mean([m[k] for m in per_repeat])) for k in METRIC_KEYS + ["brier"]},
            "pooled_oof_repeat0": per_repeat[0],
            "cluster_bootstrap_ci_repeat0": cluster_bootstrap_ci(y, oof[c][0], g),
            "fold_mean": fm[METRIC_KEYS].mean().to_dict(),
            "fold_sd": fm[METRIC_KEYS].std().to_dict(),
            "fold_min": fm[METRIC_KEYS].min().to_dict(),
            "n_folds": len(fm),
            "selected_params_counts": pd.Series([str(p) for p in params[c]]).value_counts().head(3).to_dict(),
        }
        print(c, {k: round(v, 4) for k, v in cv[c]["pooled_oof_mean_over_repeats"].items()})

    oof_df = df[["source", "paper_id", "group", "label", "n_words", "n_chars", "truncated"]].copy()
    for c in CLFS:
        for r in range(N_REPEATS):
            oof_df[f"{c}_r{r}"] = oof[c][r]
    oof_df.to_csv(OUT / "oof_predictions.csv", index=False)

    # paper-grouped hold-out
    tr, te = grouped_holdout(df)
    hold = {}
    hold_pred = df.iloc[te][["review_text", "source", "paper_id", "group", "label", "n_words",
                             "truncated"] + MARKER_NAMES].copy()
    for c in CLFS:
        m, bp = tuned(c, X[tr], y[tr], g[tr], inner_splits=5)
        p = predict(m, X[te])
        hold_pred[c] = p
        hold[c] = {"metrics": metrics(y[te], p), "ci": cluster_bootstrap_ci(y[te], p, g[te]), "params": bp}
        print("holdout", c, {k: round(hold[c]["metrics"][k], 4) for k in METRIC_KEYS})
    hold_pred.to_csv(OUT / "holdout_predictions.csv", index=False)
    np.save(OUT / "holdout_train_idx.npy", tr)
    np.save(OUT / "holdout_test_idx.npy", te)

    save("e01_main_cv", {
        "duplicate_audit": audit,
        "dedup_corpus": {"n": len(df), "human": int((y == 0).sum()), "ai": int((y == 1).sum()),
                         "manuscripts": int(df.group.nunique()),
                         "by_source": df.source.value_counts().to_dict()},
        "protocol": "5 repeats x 5-fold StratifiedGroupKFold (group = manuscript); nested 3-fold grouped grid search on training folds; same grids as paper",
        "repeated_grouped_cv": cv,
        "fold_metrics": fold_metrics,
        "holdout": {"n_train": len(tr), "n_test": len(te),
                    "test_by_source": df.iloc[te].source.value_counts().to_dict(),
                    "results": hold},
        "runtime_s": time.time() - t0,
    })


if __name__ == "__main__":
    main()
