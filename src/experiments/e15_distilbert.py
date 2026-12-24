"""E15 — Fine-tuned transformer text classifier (DistilBERT) baseline.

Fine-tuned on the training partition of the manuscript-grouped hold-out split (3 epochs,
lr 2e-5, max 512 tokens, batch 16, seed 42), evaluated on the hold-out and on the
out-of-distribution human corpora of E07 (false-positive rate with manuscript-cluster CI).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import AI_SOURCES, DATA, OUT, RANDOM_SEED, cluster_bootstrap_ci, load_corpus, metrics, save
from e07_external_polished import cluster_ci

NAME = "distilbert-base-uncased"
EPOCHS, LR, MAXLEN, BS = 3, 2e-5, 512, 16


def batches(tok, texts, labels=None, shuffle=False):
    idx = np.arange(len(texts))
    if shuffle:
        np.random.default_rng(RANDOM_SEED).shuffle(idx)
    for i in range(0, len(idx), BS):
        j = idx[i:i + BS]
        enc = tok([texts[k] for k in j], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor(labels[j])
        yield enc


def predict(model, tok, texts, dev):
    model.eval(); out = []
    with torch.no_grad():
        for enc in batches(tok, list(texts)):
            enc = {k: v.to(dev) for k, v in enc.items()}
            out.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def main():
    torch.manual_seed(RANDOM_SEED)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    df = load_corpus()
    tr = np.load(OUT / "holdout_train_idx.npy"); te = np.load(OUT / "holdout_test_idx.npy")
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2).to(dev)
    Xtr = df.review_text.values[tr].tolist(); ytr = df.label.values[tr]
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(Xtr) / BS))
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train(); tot = 0.0
        for enc in batches(tok, Xtr, ytr, shuffle=True):
            enc = {k: v.to(dev) for k, v in enc.items()}
            loss = model(**enc).loss; loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(); tot += loss.item()
        print(f"epoch {ep} loss {tot:.3f} ({time.time() - t0:.0f}s)", flush=True)
    train_s = time.time() - t0
    t1 = time.perf_counter()
    p = predict(model, tok, df.review_text.values[te], dev)
    ms = 1000 * (time.perf_counter() - t1) / len(te)
    y, g = df.label.values[te], df.group.values[te]
    res = {"model": NAME, "epochs": EPOCHS, "lr": LR, "max_len": MAXLEN, "train_seconds": train_s,
           "inference_ms_per_review": ms, "holdout": metrics(y, p), "holdout_ci": cluster_bootstrap_ci(y, p, g, n_boot=500),
           "recall_by_ai_source": {s: float((p[df.source.values[te] == s] >= .5).mean()) for s in AI_SOURCES}}
    iclr = pd.read_csv(DATA / "recent_reviews_iclr2024.csv"); elife = pd.read_csv(DATA / "elife_biomedical_reviews.csv")
    egu = pd.read_csv(DATA / "egu_geoscience_reviews.csv").drop_duplicates("review_text")
    ext = {"ICLR 2024": (iclr.review_text, iclr.paper_id), "eLife": (elife.review_text, elife.article_id),
           "EGU": (egu.review_text, egu.preprint_id)}
    # polished PeerRead reviews are not evaluated here: their manuscripts may be in this model's training partition
    res["external_fpr"] = {}
    for k, (t, gg) in ext.items():
        pe = predict(model, tok, t.astype(str).tolist(), dev) >= .5
        res["external_fpr"][k] = {"n": len(pe), "fp": int(pe.sum()), "fpr": float(pe.mean()), "fpr_ci95_cluster": cluster_ci(pe, gg.astype(str).values)}
    print({k: round(v, 4) for k, v in res["holdout"].items() if isinstance(v, float)}, res["recall_by_ai_source"])
    print({k: v["fpr"] for k, v in res["external_fpr"].items()})
    save("e15_distilbert", res)


if __name__ == "__main__":
    main()
