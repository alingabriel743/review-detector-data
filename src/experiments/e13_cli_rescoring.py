"""E13 — Independent re-scoring of marker values with two other LLM families via CLIs.

Extractors: Gemini Neon (Antigravity CLI) and GPT-6.3-astra (Codex CLI), using the
paper's exact property definitions (Appendix A, Prompt B) and the same 3,000-character
truncation. Reviews are scored in mixed batches of 10 (shuffled across sources, IDs only,
no source information), each review scored independently.

Sets:
  S1  400 unique reviews, stratified: 100 human, 100 neutral GPT-4o, 100 adversarial
      Claude, 100 adversarial GPT 5.4 -> Gemini + GPT.
  S2  stability: the first 100 S1 reviews re-scored by Gemini in a second, reshuffled pass.
  S3  200 human reviews before and after grammar-only polishing -> Gemini (same extractor
      for both versions).
Usage: python e13_cli_rescoring.py prepare | run gemini S1 | run gpt S1 | ... | collect
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, MARKER_NAMES, OUT, RANDOM_SEED, load_corpus

WORK = OUT / "cli_rescoring"
WORK.mkdir(exist_ok=True)
BATCH = 10

HEADER = """You are a linguistic analyst evaluating the writing characteristics of academic peer reviews.

Below are {n} independent peer reviews, each with an ID. Score EACH review on its own (do not compare reviews with each other) on the following 8 textual properties from 0.0 (not present at all) to 1.0 (very strongly present). Be precise and use the full range of scores.

PROPERTIES:
1. standardized_structure: How rigidly does the text follow a templated structure with clearly labeled sections (e.g., Summary, Strengths, Weaknesses)?
2. predictable_criticism: How much does the text rely on common, formulaic critique phrases (e.g., "needs ablation study", "stronger baselines") rather than paper-specific criticism?
3. excessive_balance: How diplomatically balanced is the tone? Does it systematically pair criticism with positive framing?
4. linguistic_homogeneity: How uniform are the grammar, sentence length, and tone throughout the text?
5. generic_domain_language: How much does the text use broad academic phrases (e.g., "novel approach", "significant contribution") rather than precise technical language?
6. conceptual_feedback: How much does the feedback stay at a high/conceptual level without referencing specific lines, pages, figures, or tables?
7. absence_personal_signals: How absent are personal voice markers (e.g., "I think", "I found", "in my experience", expressions of uncertainty)?
8. repetition_patterns: How much repetitive or templated phrasing appears across sections?

Do not use any tools, do not read or write files. Respond ONLY with JSON Lines: exactly one line per review, in the same order, each line of the form
{{"id": "<ID>", "standardized_structure": 0.0, "predictable_criticism": 0.0, "excessive_balance": 0.0, "linguistic_homogeneity": 0.0, "generic_domain_language": 0.0, "conceptual_feedback": 0.0, "absence_personal_signals": 0.0, "repetition_patterns": 0.0}}
No other text.

"""


def prepare():
    df = load_corpus()
    groups = {"human": df[df.label == 0], "genreview_ai_neutral": df[df.source == "genreview_ai_neutral"],
              "adversarial_bedrock_claude": df[df.source == "adversarial_bedrock_claude"],
              "adversarial_gpt": df[df.source == "adversarial_gpt"]}
    s1 = pd.concat([g.sample(100, random_state=RANDOM_SEED).assign(stratum=k) for k, g in groups.items()])
    s1 = s1.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    s1["id"] = [f"S1-{i:03d}" for i in range(len(s1))]
    s1[["id", "stratum", "source", "group", "label", "review_text"] + MARKER_NAMES].to_csv(WORK / "S1_items.csv", index=False)
    s2 = s1.iloc[:100].sample(frac=1, random_state=RANDOM_SEED + 1).copy()
    s2["id"] = s2["id"].str.replace("S1", "S2")
    s2[["id", "stratum", "source", "review_text"]].to_csv(WORK / "S2_items.csv", index=False)
    pol = pd.read_csv(DATA / "polished_reviews.csv")
    s3 = pd.concat([pd.DataFrame({"pair": range(len(pol)), "version": "original", "review_text": pol.review_text}),
                    pd.DataFrame({"pair": range(len(pol)), "version": "polished", "review_text": pol.polished_text})])
    s3 = s3.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    s3["id"] = [f"S3-{i:03d}" for i in range(len(s3))]
    s3.to_csv(WORK / "S3_items.csv", index=False)
    print(len(s1), len(s2), len(s3))


def prompt_for(items: pd.DataFrame) -> str:
    body = "".join(f'=== REVIEW ID: {r.id} ===\n"""\n{str(r.review_text)[:3000]}\n"""\n\n' for r in items.itertuples())
    return HEADER.format(n=len(items)) + body


def call(engine: str, prompt: str, out_file: Path) -> str:
    if engine == "gemini":
        r = subprocess.run(["agy", "--model", "Gemini Neon (Medium)", "--mode", "auto", "-p", prompt],
                           capture_output=True, text=True, timeout=900, cwd=str(WORK))
        return r.stdout
    r = subprocess.run(["codex", "exec", "-m", "gpt-6.3-astra", "-c", "model_reasoning_effort=medium",
                        "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-o", str(out_file), "-"],
                       input=prompt, capture_output=True, text=True, timeout=900, cwd=str(WORK))
    return out_file.read_text() if out_file.exists() else r.stdout


def parse(text: str, ids: list[str]) -> dict:
    got = {}
    for line in text.splitlines():
        m = re.search(r"\{.*\}", line)
        if not m:
            continue
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if d.get("id") in ids and all(k in d for k in MARKER_NAMES):
            vals = [float(d[k]) for k in MARKER_NAMES]
            if all(0 <= v <= 1 for v in vals):
                got[d["id"]] = dict(zip(MARKER_NAMES, vals))
    return got


def run(engine: str, set_name: str, workers: int = 4):
    items = pd.read_csv(WORK / f"{set_name}_items.csv")
    res_path = WORK / f"{set_name}_{engine}.jsonl"
    done = {}
    if res_path.exists():
        for l in res_path.read_text().splitlines():
            d = json.loads(l); done[d["id"]] = d
    todo = items[~items.id.isin(done)]
    batches = [todo.iloc[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    print(f"{engine}/{set_name}: {len(done)} done, {len(batches)} batches to run", flush=True)

    def work(k_b):
        k, b = k_b
        ids = b.id.tolist()
        for attempt in range(3):
            raw = call(engine, prompt_for(b), WORK / f"_{set_name}_{engine}_{k}_{attempt}.txt")
            (WORK / "raw").mkdir(exist_ok=True)
            (WORK / "raw" / f"{set_name}_{engine}_{k}_{attempt}.txt").write_text(raw or "")
            got = parse(raw or "", ids)
            if len(got) == len(ids):
                return got
            b = b[~b.id.isin(got)] if got else b
            ids = b.id.tolist()
            if got:
                with open(res_path, "a") as f:
                    for i, s in got.items():
                        f.write(json.dumps({"id": i, **s}) + "\n")
        return {}

    with cf.ThreadPoolExecutor(workers) as ex:
        for got in ex.map(work, enumerate(batches)):
            with open(res_path, "a") as f:
                for i, s in got.items():
                    f.write(json.dumps({"id": i, **s}) + "\n")
            print(f"  +{len(got)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 4)
