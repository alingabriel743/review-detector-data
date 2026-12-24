"""E16 — Leave-one-generator/strategy-out for fine-tuned DistilBERT (same protocol as E03/E03b,
one grouped human fold as test to bound runtime: human test = fold 0 of grouped_folds(human)).
Compares transfer of a raw-text transformer with the marker-based classifier.
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import MARKER_NAMES, RANDOM_SEED, grouped_folds, load_corpus, metrics, save
from e03_generator_holdout import SCENARIOS
from e15_distilbert import BS, EPOCHS, LR, NAME, batches, predict


def train(texts, labels, dev):
    torch.manual_seed(RANDOM_SEED)
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(texts) / BS))
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    for _ in range(EPOCHS):
        model.train()
        for enc in batches(tok, texts, labels, shuffle=True):
            enc = {k: v.to(dev) for k, v in enc.items()}
            model(**enc).loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
    return model, tok


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    df = load_corpus(); y = df.label.values; X = df[MARKER_NAMES].values; g = df.group.values
    human = df[df.label == 0]
    a, b = grouped_folds(human, 5, RANDOM_SEED)[0]
    h_tr, h_te = human.index[a].values, human.index[b].values
    res = {"protocol": "human train = grouped folds 1-4, human test = fold 0; AI train = remaining sources minus held-out manuscripts; AI test = all reviews of held-out source(s)"}
    for name, held in SCENARIOS.items():
        hg = set(df[df.source.isin(held)].group)
        ai_tr = df.index[(df.label == 1) & ~df.source.isin(held) & ~df.group.isin(hg)].values
        ai_te = df.index[df.source.isin(held)].values
        tr = np.concatenate([h_tr, ai_tr]); te = np.concatenate([h_te, ai_te])
        model, tok = train(df.review_text.values[tr].tolist(), y[tr], dev)
        p = predict(model, tok, df.review_text.values[te], dev)
        m = metrics(y[te], p)
        res[name] = {"distilbert": {"recall_held_out": float((p[len(h_te):] >= .5).mean()), "fpr": m["fpr"], "auc_roc": m["auc_roc"]},
                     "n_test_ai": int(len(ai_te)), "n_test_human": int(len(h_te))}
        print(name, res[name], flush=True)
        del model
        if dev == "mps":
            torch.mps.empty_cache()
    save("e16_distilbert_logo", res)


if __name__ == "__main__":
    main()
