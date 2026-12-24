"""E09 — Evidence-retrieval evaluation (formerly 'RAG').

(a) Reproduces the original protocol and explains Table 10's 3.2 + 0.3 = 3.5:
    full 7,772-row index, K+1 candidates, exact-text matches removed -> fewer than K returned.
(b) Corrected protocol: de-duplicated corpus, index = paper-grouped TRAINING split only,
    queries = ALL hold-out reviews, neighbours from the same manuscript excluded, list
    always refilled to K. Metrics: top-1 label agreement, Precision@K, HitRate@K
    (share of queries with >=1 same-class neighbour in top K; NOT recall, which is undefined
    for label-level relevance with ~1,000+ relevant items), MRR, analytical random baseline, per class + macro, paper-cluster bootstrap CIs.
"""

from __future__ import annotations

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from common import OUT, RANDOM_SEED, load_corpus, save

KS = [1, 5, 10]


def encode(model, texts):
    return model.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def old_protocol(model):
    full = load_corpus(dedup=False, official_only=False)
    E = encode(model, full.review_text)
    idx = faiss.IndexFlatIP(E.shape[1]); idx.add(E)
    rng = np.random.default_rng(RANDOM_SEED)
    out = {}
    for lab, name in [(0, "human"), (1, "ai")]:
        q = rng.choice(np.where(full.label == lab)[0], 100, replace=False)
        _, I = idx.search(E[q], 6)
        ret, same, cross = [], [], []
        for qi, row in zip(q, I):
            keep = [j for j in row if full.review_text.iat[j].strip() != full.review_text.iat[qi].strip()][:5]
            ret.append(len(keep)); same.append(sum(full.label.iat[j] == lab for j in keep)); cross.append(len(keep) - same[-1])
        out[name] = {"avg_returned": float(np.mean(ret)), "avg_same_class": float(np.mean(same)),
                     "avg_cross_class": float(np.mean(cross)), "share_queries_with_fewer_than_5": float(np.mean(np.array(ret) < 5))}
    return out


def evaluate(E_tr, lab_tr, grp_tr, E_te, lab_te, grp_te, kmax=10, overfetch=60):
    idx = faiss.IndexFlatIP(E_tr.shape[1]); idx.add(E_tr)
    S, I = idx.search(E_te, overfetch)
    rows = []
    for q in range(len(E_te)):
        nb = [j for j in I[q] if j >= 0 and grp_tr[j] != grp_te[q]][:kmax]
        rel = np.array([lab_tr[j] == lab_te[q] for j in nb], dtype=float)
        first = np.argmax(rel) + 1 if rel.any() else np.inf
        r = {"label": lab_te[q], "group": grp_te[q], "returned": len(nb), "rr": 0.0 if first == np.inf else 1.0 / first,
             "sim_top1": float(S[q][list(I[q]).index(nb[0])]) if nb else np.nan}
        for k in KS:
            r[f"p@{k}"] = rel[:k].mean(); r[f"hit@{k}"] = float(rel[:k].any())
        r["vote5_correct"] = float(rel[:5].mean() > 0.5)
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(R, n_boot=1000, index_labels=None):
    cols = [f"p@{k}" for k in KS] + [f"hit@{k}" for k in KS] + ["rr", "vote5_correct", "sim_top1"]
    out = {}
    for name, part in [("human", R[R.label == 0]), ("ai", R[R.label == 1])]:
        out[name] = {"n": len(part), **part[cols].mean().to_dict(), "avg_same_class_in_top5": float(5 * part["p@5"].mean())}
    out["macro"] = {c: (out["human"][c] + out["ai"][c]) / 2 for c in cols}
    if index_labels is not None:
        # analytical random-retrieval baseline: q = share of the query's class in the index
        rb = {}
        for name, lab in [("human", 0), ("ai", 1)]:
            q = float((index_labels == lab).mean())
            rb[name] = {"p@k": q, **{f"hit@{k}": 1 - (1 - q) ** k for k in KS}, "rr": -q * np.log(q) / (1 - q)}
        rb["macro"] = {k: (rb["human"][k] + rb["ai"][k]) / 2 for k in rb["human"]}
        out["random_retrieval_baseline"] = rb
    rng = np.random.default_rng(RANDOM_SEED)
    groups = R.group.unique(); gidx = {g: np.where(R.group.values == g)[0] for g in groups}
    boot = {c: [] for c in ["p@1", "p@5", "rr"]}
    for _ in range(n_boot):
        ii = np.concatenate([gidx[g] for g in rng.choice(groups, len(groups))])
        B = R.iloc[ii]
        for c in boot:
            boot[c].append((B[B.label == 0][c].mean() + B[B.label == 1][c].mean()) / 2)
    out["macro_ci95"] = {c: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for c, v in boot.items()}
    out["all_queries_received_k10"] = bool((R.returned == 10).all())
    return out


def main():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    res = {"original_protocol_reproduction": old_protocol(model)}
    print(res)
    df = load_corpus()
    tr = np.load(OUT / "holdout_train_idx.npy"); te = np.load(OUT / "holdout_test_idx.npy")
    E = encode(model, df.review_text)
    lab, grp = df.label.values, df.group.values
    R = evaluate(E[tr], lab[tr], grp[tr], E[te], lab[te], grp[te])
    res["corrected_holdout"] = summarize(R, index_labels=lab[tr])
    res["corrected_holdout"]["n_index"] = len(tr); res["corrected_holdout"]["n_queries"] = len(te)
    # by AI source
    src = df.source.values[te]
    res["corrected_by_source"] = {s: {"n": int((src == s).sum()), "p@1": float(R["p@1"][src == s].mean()),
                                      "p@5": float(R["p@5"][src == s].mean()), "mrr": float(R["rr"][src == s].mean())}
                                  for s in np.unique(src)}
    # paper-level leakage check: index = whole de-duplicated corpus, same hold-out queries,
    # excluding (i) only the query itself vs (ii) every review of the query's manuscript
    rid = np.arange(len(df)).astype(str)
    R_self = evaluate(E, lab, rid, E[te], lab[te], rid[te])
    R_paper = evaluate(E, lab, grp, E[te], lab[te], grp[te])
    res["leakage_check_full_index"] = {
        "exclude_self_only": summarize(R_self, n_boot=10)["macro"],
        "exclude_same_manuscript": summarize(R_paper, n_boot=10)["macro"],
    }
    print(res["corrected_holdout"]["macro"], res["corrected_holdout"]["macro_ci95"])
    save("e09_retrieval", res)


if __name__ == "__main__":
    main()
