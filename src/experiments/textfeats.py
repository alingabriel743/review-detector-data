"""Conventional (non-LLM) text representations used as baselines."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

FIRST_PERSON = re.compile(r"\b(i|me|my|mine|i'm|i've|i'd|i'll)\b", re.I)
HEDGES = re.compile(r"\b(might|may|could|perhaps|possibly|seems?|appears?|somewhat|likely|unclear)\b", re.I)
FUNCTION_WORDS = ["the", "of", "and", "to", "a", "in", "is", "that", "this", "it", "for", "be", "are",
                  "with", "as", "not", "on", "but", "however", "also", "would", "should"]
STYLO_NAMES = (["n_words", "n_sentences", "mean_sent_len", "sd_sent_len", "mean_word_len", "type_token_ratio",
                "first_person_rate", "hedge_rate", "comma_rate", "question_rate", "exclam_rate", "paren_rate",
                "digit_rate", "upper_rate", "newline_rate", "bullet_rate", "heading_rate", "colon_rate",
                "long_word_rate"] + [f"fw_{w}" for w in FUNCTION_WORDS])


def stylometric(text: str) -> list[float]:
    words = re.findall(r"[A-Za-z']+", text)
    nw = max(1, len(words))
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    sl = np.array([len(s.split()) for s in sents]) if sents else np.array([0])
    lw = [w.lower() for w in words]
    lines = text.splitlines() or [""]
    nl = max(1, len(lines))
    feats = [
        len(words), len(sents), sl.mean(), sl.std(), np.mean([len(w) for w in words]) if words else 0,
        len(set(lw)) / nw, len(FIRST_PERSON.findall(text)) / nw, len(HEDGES.findall(text)) / nw,
        text.count(",") / nw, text.count("?") / nw, text.count("!") / nw, text.count("(") / nw,
        sum(c.isdigit() for c in text) / max(1, len(text)), sum(c.isupper() for c in text) / max(1, len(text)),
        len(lines) / nw, sum(bool(re.match(r"\s*([-*•]|\d+[.)])\s", l)) for l in lines) / nl,
        sum(bool(re.match(r"\s*(#+\s|\*\*[^*]+\*\*\s*$|[A-Z][A-Za-z ]{2,40}:\s*$)", l)) for l in lines) / nl,
        text.count(":") / nw, sum(len(w) >= 10 for w in words) / nw,
    ]
    feats += [lw.count(w) / nw for w in FUNCTION_WORDS]
    return [float(f) for f in feats]


def stylometric_frame(texts) -> pd.DataFrame:
    return pd.DataFrame([stylometric(t) for t in texts], columns=STYLO_NAMES)


def gpt2_scores(texts, model_name: str = "gpt2", max_tokens: int = 512, batch: int = 8) -> pd.DataFrame:
    """Zero-shot detector features: log-perplexity and mean log-rank under GPT-2."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name).to(dev).eval()
    out = []
    texts = list(texts)
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", truncation=True, max_length=max_tokens, padding=True).to(dev)
        with torch.no_grad():
            logits = model(**enc).logits[:, :-1].float()
        tgt = enc.input_ids[:, 1:]
        mask = enc.attention_mask[:, 1:].bool()
        lp = torch.log_softmax(logits, -1)
        tok_lp = lp.gather(-1, tgt[..., None]).squeeze(-1)
        rank = (lp > tok_lp[..., None]).sum(-1) + 1
        for j in range(tgt.shape[0]):
            m = mask[j]
            out.append({"log_ppl": float(-tok_lp[j][m].mean()), "mean_log_rank": float(torch.log(rank[j][m].float()).mean())})
    return pd.DataFrame(out)
