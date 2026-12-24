import sys,json
sys.path.insert(0,"../src/experiments")
"""E07 — Out-of-distribution human reviews and grammar-polished reviews, all text-computable representations.

Each representation is trained on the full corpus (official reviews; manuscripts of the polished
reviews excluded) and the share of external HUMAN reviews flagged as AI (false-positive rate) is
reported with a manuscript-cluster bootstrap 95% CI:
  ICLR 2024 (n=200, OpenReview), eLife (n=600, biomedical), EGU (unique RC texts, geoscience),
  PeerRead reviews before / after grammar-only polishing by Gemini (unique texts).
LLM-based markers are not available for these corpora without new proprietary inference; the
marker pipeline is represented by the deterministic rule-based extractor here (the polishing effect
on LLM-based markers is analysed with a single extractor in E13).
"""


import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import DATA, MARKER_NAMES, RANDOM_SEED, align_rulebased, load_corpus, normalize_typography, save
from feature_extractor import extract_markers_rulebased
from models import FIXED_XGB, base_model
from textfeats import stylometric_frame


def cluster_ci(flags, groups, n_boot=2000):
    flags = np.asarray(flags, float); groups = np.asarray(groups)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(ug))]
    rng = np.random.default_rng(RANDOM_SEED); bs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(ug), len(ug))])
        bs.append(flags[idx].mean())
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    df = load_corpus()
    pol = pd.read_csv(DATA / "polished_reviews.csv")
    pol = pol.assign(_t=pol.review_text.str.strip()).drop_duplicates("_t").reset_index(drop=True)
    pol_groups = set(df[df.review_text.str.strip().isin(pol._t)].group)
    pol = pol[pol._t.isin(set(df.review_text.str.strip()))].reset_index(drop=True)  # official reviews only
    train = df[~df.group.isin(pol_groups)].reset_index(drop=True)
    y = train.label.values
    print("train", len(train), "excluded manuscripts", len(pol_groups), "unique polished", len(pol))

    iclr = pd.read_csv(DATA / "recent_reviews_iclr2024.csv")
    elife = pd.read_csv(DATA / "elife_biomedical_reviews.csv")
    egu = pd.read_csv(DATA / "egu_geoscience_reviews.csv").drop_duplicates("review_text")
    ext = {
        "ICLR 2024": (iclr.review_text.astype(str), iclr.paper_id.astype(str)),
        "eLife": (elife.review_text.astype(str), elife.article_id.astype(str)),
        "EGU": (egu.review_text.astype(str), egu.preprint_id.astype(str)),
        "PeerRead, before polishing": (pol.review_text.astype(str), pol.paper_id.astype(str)),
        "PeerRead, after grammar-only polishing": (pol.polished_text.astype(str), pol.paper_id.astype(str)),
    }
    ext = {k: (t.reset_index(drop=True), g.reset_index(drop=True)) for k, (t, g) in ext.items()}

    w = (y == 0).sum() / (y == 1).sum()
    reps = {}
    for ver in ["raw", "normalized"]:
        norm = (lambda t: t) if ver == "raw" else (lambda t: [normalize_typography(x) for x in t])
        Rtr = (align_rulebased(train).values if ver == "raw" else
               pd.DataFrame([extract_markers_rulebased(x) for x in norm(train.review_text)])[MARKER_NAMES].values)
        reps[f"Rule-based markers + XGBoost [{ver}]"] = (
            base_model("XGBoost", y).set_params(**FIXED_XGB).fit(Rtr, y),
            (lambda nn: lambda t: pd.DataFrame([extract_markers_rulebased(x) for x in nn(t)])[MARKER_NAMES].values)(norm))
        Str = stylometric_frame(norm(train.review_text)).values
        reps[f"Stylometric + XGBoost [{ver}]"] = (base_model("XGBoost", y).set_params(**FIXED_XGB).fit(Str, y),
                                                  (lambda nn: lambda t: stylometric_frame(nn(t)).values)(norm))
        for name, kw in [("TF-IDF word + LR", dict(ngram_range=(1, 2))), ("TF-IDF char + LR", dict(analyzer="char_wb", ngram_range=(3, 5)))]:
            v = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=50000, **kw)
            m = LogisticRegression(max_iter=5000, C=4.0, class_weight={0: 1, 1: w}).fit(v.fit_transform(norm(train.review_text)), y)
            reps[f"{name} [{ver}]"] = (m, (lambda vv, nn: (lambda t: vv.transform(nn(t))))(v, norm))

    res = {"n_train": len(train), "n_unique_polished": len(pol), "external": {}}
    for cname, (texts, groups) in ext.items():
        res["external"][cname] = {"n": len(texts), "n_manuscripts": int(groups.nunique()),
                                  "median_words": float(texts.str.split().str.len().median())}
        for rname, (m, f) in reps.items():
            p = m.predict_proba(f(texts))[:, 1]; flags = p >= .5
            res["external"][cname][rname] = {"fp": int(flags.sum()), "fpr": float(flags.mean()),
                                             "fpr_ci95_cluster": cluster_ci(flags, groups)}
        print(cname, {r: round(v["fpr"], 4) for r, v in res["external"][cname].items() if isinstance(v, dict)}, flush=True)
    json.dump(res, open("e07b.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
