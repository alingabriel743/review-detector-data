"""E13b — Analysis of the CLI re-scoring (see e13_cli_rescoring.py).

1. Agreement Claude Sonnet 4.6 (original) vs Gemini vs GPT per marker: ICC(2,1), ICC(3,1),
   Pearson, Spearman, MAD; overall and by stratum.
2. Self-recognition test: is Claude's divergence from the independent extractors larger on
   Claude-generated adversarial reviews than on GPT-generated adversarial reviews?
   (difference in mean |Claude - consensus(Gemini, GPT)|, paired-free permutation test)
3. Classification transfer: XGBoost trained on Claude-scored training data (S1 manuscripts
   excluded), applied to S1 scored by each extractor (after per-extractor z-score
   alignment to the Claude scale estimated on human reviews only) -> accuracy, AUC; plus
   within-extractor grouped CV on S1 (does each extractor's marker space separate classes?).
4. Stability: Gemini scores of the same 100 reviews in two independent passes.
5. Polishing: Gemini scores of 200 reviews before vs after grammar-only polishing (paired).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from common import MARKER_NAMES, RANDOM_SEED, load_corpus, metrics, save
from e12_extractor_agreement import compare, icc
from e13_cli_rescoring import WORK
from models import FIXED_XGB, base_model


def load(set_name, engine):
    files = [WORK / f"{set_name}_{engine}.jsonl"]
    if set_name == "S1":  # S1b = top-up of official human reviews, scored identically
        files.append(WORK / f"S1b_{engine}.jsonl")
    if not files[0].exists():
        raise FileNotFoundError(files[0])
    rows = [json.loads(l) for f in files if f.exists() for l in f.read_text().splitlines()]
    return pd.DataFrame(rows).drop_duplicates("id", keep="last").set_index("id")


def main():
    s1 = pd.concat([pd.read_csv(WORK / "S1_items.csv"), pd.read_csv(WORK / "S1b_items.csv")]).set_index("id")
    # keep only reviews that belong to the analysis corpus (official PeerRead reviews on the human side)
    corpus_texts = set(load_corpus().review_text.str.strip())
    n_before = len(s1)
    s1 = s1[s1.review_text.astype(str).str.strip().isin(corpus_texts)]
    ext = {"claude": s1[MARKER_NAMES]}
    for e in ["gemini", "gpt"]:
        try:
            ext[e] = load("S1", e)[MARKER_NAMES]
        except FileNotFoundError:
            pass
    common_ids = s1.index
    for e in ext:
        common_ids = common_ids.intersection(ext[e].index)
    s1 = s1.loc[common_ids]; ext = {k: v.loc[common_ids] for k, v in ext.items()}
    res = {"n_sampled": n_before, "n_common": len(common_ids), "n_by_stratum": s1.stratum.value_counts().to_dict(), "agreement": {}}
    names = list(ext)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            res["agreement"][f"{a}_vs_{b}"] = {"overall": compare(ext[a], ext[b]),
                                               **{st: compare(ext[a][s1.stratum == st], ext[b][s1.stratum == st])
                                                  for st in s1.stratum.unique()}}
    # summary: median ICC(2,1) across markers
    res["agreement_summary_median_icc2"] = {k: float(np.median([v["overall"][m]["icc2_1"] for m in MARKER_NAMES]))
                                            for k, v in res["agreement"].items()}
    res["agreement_summary_median_spearman"] = {k: float(np.median([v["overall"][m]["spearman"] for m in MARKER_NAMES]))
                                                for k, v in res["agreement"].items()}
    # 2) self-recognition
    others = [e for e in ext if e != "claude"]
    if others:
        cons = sum(ext[e] for e in others) / len(others)
        dev = (ext["claude"] - cons).abs().mean(1)
        sdev = (ext["claude"] - cons).mean(1)
        dc = dev[s1.stratum == "adversarial_bedrock_claude"]; dg = dev[s1.stratum == "adversarial_gpt"]
        obs = dc.mean() - dg.mean()
        pool = np.concatenate([dc, dg]); rng = np.random.default_rng(RANDOM_SEED); cnt = 0
        for _ in range(10000):
            rng.shuffle(pool); cnt += abs(pool[:len(dc)].mean() - pool[len(dc):].mean()) >= abs(obs)
        res["self_recognition"] = {
            "reference": "mean of " + " & ".join(others),
            "mean_abs_dev_claude_generated": float(dc.mean()), "mean_abs_dev_gpt_generated": float(dg.mean()),
            "difference": float(obs), "permutation_p": (cnt + 1) / 10001,
            "mean_signed_dev_by_stratum": sdev.groupby(s1.stratum).mean().to_dict(),
            "mean_abs_dev_by_stratum": dev.groupby(s1.stratum).mean().to_dict(),
        }
    # 3) classification within each extractor's space (5-fold CV on S1) and transfer
    y = s1.label.values
    res["within_extractor_cv_s1"] = {}
    for e, X in ext.items():
        p = cross_val_predict(base_model("XGBoost", y).set_params(**FIXED_XGB), X.values, y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED), method="predict_proba")[:, 1]
        m = metrics(y, p)
        res["within_extractor_cv_s1"][e] = {k: m[k] for k in ["accuracy", "auc_roc", "f1", "fpr", "fnr"]}
    df = load_corpus()
    train = df[~df.group.isin(set(s1.group))]
    clf = base_model("XGBoost", train.label.values).set_params(**FIXED_XGB).fit(train[MARKER_NAMES].values, train.label.values)
    res["transfer_claude_trained_model"] = {}
    for e, X in ext.items():
        p = clf.predict_proba(X.values)[:, 1]
        m = metrics(y, p)
        res["transfer_claude_trained_model"][e] = {k: m[k] for k in ["accuracy", "auc_roc", "fpr", "fnr"]}
    # 4) stability
    try:
        s2 = pd.read_csv(WORK / "S2_items.csv")
        g2 = load("S2", "gemini")
        s2 = s2[s2.id.isin(g2.index) & s2.id.str.replace("S2", "S1").isin(s1.index)]
        a = ext["gemini"].reindex(s2.id.str.replace("S2", "S1")).values
        b = g2.loc[s2.id, MARKER_NAMES].values
        ok = ~np.isnan(a).any(1)
        res["stability_gemini_two_passes"] = {
            "n": int(ok.sum()),
            "per_marker": {m: {"icc2_1": icc(a[ok, k], b[ok, k])[0], "mean_abs_diff": float(np.abs(a[ok, k] - b[ok, k]).mean())}
                           for k, m in enumerate(MARKER_NAMES)}}
    except FileNotFoundError:
        pass
    # 5) polishing (same extractor for both versions)
    try:
        s3 = pd.read_csv(WORK / "S3_items.csv")
        g3 = load("S3", "gemini")
        s3 = s3[s3.id.isin(g3.index)].join(g3[MARKER_NAMES], on="id")
        # de-duplicate pairs whose original text is identical (PeerRead duplicates)
        orig_txt = s3[s3.version == "original"].set_index("pair").review_text.astype(str).str.strip()
        keep_pairs = set(orig_txt.drop_duplicates().index)
        s3 = s3[s3.pair.isin(keep_pairs)]
        piv = s3.pivot_table(index="pair", columns="version", values=MARKER_NAMES)
        piv = piv.dropna()
        out = {"n_pairs": len(piv)}
        for m in MARKER_NAMES:
            o, p_ = piv[(m, "original")], piv[(m, "polished")]
            out[m] = {"original": float(o.mean()), "polished": float(p_.mean()), "diff": float((p_ - o).mean()),
                      "wilcoxon_p": float(stats.wilcoxon(p_, o).pvalue) if (p_ != o).any() else 1.0}
        res["polishing_gemini_paired"] = out
        # classifier-level effect with ONE extractor: XGBoost trained on the Gemini-scored sample
        # (reviews identical to a polished original excluded), applied to both versions
        pol_orig = set(s3[s3.version == "original"].review_text.astype(str).str.strip())
        keep = ~s1.review_text.astype(str).str.strip().isin(pol_orig)
        Xg, yg = ext["gemini"][keep.values].values, s1.label.values[keep.values]
        gm = base_model("XGBoost", yg).set_params(**FIXED_XGB).fit(Xg, yg)
        po = s3[s3.version == "original"].set_index("pair")[MARKER_NAMES]
        pp = s3[s3.version == "polished"].set_index("pair")[MARKER_NAMES]
        both = po.index.intersection(pp.index)
        fo = gm.predict_proba(po.loc[both].values)[:, 1] >= .5
        fp_ = gm.predict_proba(pp.loc[both].values)[:, 1] >= .5
        res["polishing_gemini_classifier"] = {"n_train": int(keep.sum()), "n_pairs": int(len(both)),
                                              "fpr_original": float(fo.mean()), "fpr_polished": float(fp_.mean()),
                                              "flipped_human_to_ai": int((~fo & fp_).sum()), "flipped_ai_to_human": int((fo & ~fp_).sum())}
        res["ai_reference_gemini_s1"] = ext["gemini"][s1.label == 1].mean().to_dict()
        res["human_reference_gemini_s1"] = ext["gemini"][s1.label == 0].mean().to_dict()
    except FileNotFoundError:
        pass
    print(json.dumps({k: res[k] for k in ["n_common", "agreement_summary_median_icc2", "agreement_summary_median_spearman"]}, indent=1))
    for k in ["self_recognition", "within_extractor_cv_s1", "transfer_claude_trained_model"]:
        if k in res:
            print(k, json.dumps(res[k], indent=1)[:1200])
    save("e13_rescoring_analysis", res)


if __name__ == "__main__":
    main()
