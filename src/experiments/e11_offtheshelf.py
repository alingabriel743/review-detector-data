"""E11 — Off-the-shelf AI-text detectors on the de-duplicated, paper-grouped hold-out set.

Zero-shot (no training on our data), first 512 tokens, threshold 0.5 on P(AI).
Detectors (cached locally): roberta-base-openai-detector, roberta-large-openai-detector,
Hello-SimpleAI/chatgpt-detector-roberta, TrustSafeAI/RADAR-Vicuna-7B.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import AI_SOURCES, OUT, cluster_bootstrap_ci, metrics, save

DETECTORS = {
    "roberta-base-openai-detector": "roberta-base-openai-detector",
    "roberta-large-openai-detector": "roberta-large-openai-detector",
    "chatgpt-detector-roberta (Hello-SimpleAI)": "Hello-SimpleAI/chatgpt-detector-roberta",
    "RADAR (TrustSafeAI/RADAR-Vicuna-7B)": "TrustSafeAI/RADAR-Vicuna-7B",
}


def ai_index(model, name):
    if "RADAR" in name:
        return 0  # model card: index 0 = AI-generated
    if "openai-detector" in name:
        return 0  # both OpenAI GPT-2 output detectors: index 0 = "Fake" (roberta-large ships generic LABEL_0/1)
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    for key in ["fake", "chatgpt", "ai", "label_1"]:
        if key in labels:
            return labels[key]
    raise ValueError(model.config.id2label)


def score(name, texts, batch=16):
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(dev).eval()
    k = ai_index(model, name)
    out = []
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], truncation=True, max_length=512, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            out.append(torch.softmax(model(**enc).logits.float(), -1)[:, k].cpu().numpy())
    return np.concatenate(out), 1000 * (time.perf_counter() - t0) / len(texts), model.config.id2label


def main():
    hold = pd.read_csv(OUT / "holdout_predictions.csv")
    texts = hold.review_text.astype(str).tolist(); y = hold.label.values; g = hold.group.values
    res = {"n_test": len(hold), "ours_xgboost_holdout": metrics(y, hold.XGBoost.values)}
    for label, name in DETECTORS.items():
        try:
            p, ms, id2 = score(name, texts)
        except Exception as e:  # keep going if one model is unavailable
            res[label] = {"error": str(e)}; print(label, "ERROR", e); continue
        m = metrics(y, p)
        m["ci"] = cluster_bootstrap_ci(y, p, g, n_boot=500)
        m["recall_by_ai_source"] = {s: float((p[hold.source.values == s] >= .5).mean()) for s in AI_SOURCES}
        m["inference_ms_per_review"] = ms; m["id2label"] = id2
        res[label] = m
        hold[label] = p
        print(label, {kk: round(m[kk], 4) for kk in ["accuracy", "auc_roc", "f1", "fpr", "fnr"]}, m["recall_by_ai_source"])
    hold.drop(columns=["review_text"]).to_csv(OUT / "holdout_offtheshelf_scores.csv", index=False)
    save("e11_offtheshelf", res)


if __name__ == "__main__":
    main()
