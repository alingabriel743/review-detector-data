"""Off-the-shelf AI-text detector baseline

Evaluates publicly available detectors on the same held-out test set
used for the marker-based classifiers, enabling a head-to-head comparison.

We evaluate two publicly available, well-known detectors on the same held-out
test set used for the marker-based classifiers:

  1. roberta-base-openai-detector (OpenAI / HuggingFace)
     — Fine-tuned RoBERTa trained by OpenAI to detect GPT-2 outputs.
     — Widely cited in the AI-text detection literature.
     — Model: https://huggingface.co/roberta-base-openai-detector

  2. Hello-SimpleAI/chatgpt-detector-roberta
     — Fine-tuned RoBERTa trained specifically to detect ChatGPT text.
     — More recent and relevant to our 2024-2025 AI reviews.
     — Model: https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta

Both models output a probability of being AI-generated. We threshold at 0.5
for binary classification and report Accuracy, FPR, FNR, F1, AUC-ROC.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cross_validation.utils import evaluate_binary, load_features, save_result, stratified_split  # noqa: E402

BATCH_SIZE = 16
MAX_LEN = 512


def run_detector(
    model_name: str,
    texts: list[str],
    ai_label: str,
    batch_size: int = BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Run a HuggingFace text-classification model on a list of texts.

    Returns (predictions, probabilities) where predictions are 0/1 and
    probabilities are P(AI-generated).
    """
    from transformers import pipeline as hf_pipeline

    device = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else -1)
    print(f"  Loading {model_name} (device={device})...")

    detector = hf_pipeline(
        "text-classification",
        model=model_name,
        device=device,
        truncation=True,
        max_length=MAX_LEN,
        batch_size=batch_size,
    )

    all_preds = []
    all_probs = []

    for i in tqdm(range(0, len(texts), batch_size), desc=f"  {model_name.split('/')[-1]}"):
        batch = texts[i : i + batch_size]
        results = detector(batch)
        for r in results:
            label = r["label"].upper()
            score = r["score"]
            # Determine if this label corresponds to AI-generated
            if label == ai_label.upper():
                prob_ai = score
            else:
                prob_ai = 1.0 - score
            all_probs.append(prob_ai)
            all_preds.append(1 if prob_ai >= 0.5 else 0)

    return np.array(all_preds), np.array(all_probs)


def per_subset_accuracy(test_df: pd.DataFrame, y_pred: np.ndarray) -> dict:
    """Accuracy broken down by source."""
    out = {}
    test_df = test_df.reset_index(drop=True)
    for src in test_df["source"].unique():
        idx = test_df[test_df["source"] == src].index.tolist()
        sub_pred = y_pred[idx]
        sub_true = test_df.loc[idx, "label"].values
        acc = float((sub_pred == sub_true).mean())
        errors = int((sub_pred != sub_true).sum())
        out[str(src)] = {"n": int(len(idx)), "accuracy": acc, "errors": errors}
    return out


def main():
    print("=" * 70)
    print("Off-the-shelf AI-text detector baselines")
    print("=" * 70)

    df = load_features()
    _, test = stratified_split(df)
    test = test.reset_index(drop=True)

    texts = test["review_text"].astype(str).tolist()
    y_true = test["label"].values

    print(f"Test set: {len(test)} reviews ({(y_true==0).sum()} human, {(y_true==1).sum()} AI)")

    results = {}

    # ── Detector 1: OpenAI RoBERTa detector ──────────────────────────────────
    print("\n[1/2] OpenAI RoBERTa detector (roberta-base-openai-detector)")
    try:
        y_pred1, y_proba1 = run_detector(
            "roberta-base-openai-detector",
            texts,
            ai_label="FAKE",  # this model uses REAL/FAKE labels
        )
        m1 = evaluate_binary(y_true, y_pred1, y_proba1)
        m1["per_subset"] = per_subset_accuracy(test, y_pred1)
        print(f"  Accuracy: {m1['accuracy']:.4f}  AUC: {m1['auc_roc']:.4f}  "
              f"F1: {m1['f1']:.4f}  FPR: {m1['fpr']:.4f}")
        results["roberta_openai"] = m1
    except Exception as e:
        print(f"  ERROR: {e}")
        results["roberta_openai"] = {"error": str(e)}

    # ── Detector 2: ChatGPT-specific RoBERTa ─────────────────────────────────
    print("\n[2/2] ChatGPT detector (Hello-SimpleAI/chatgpt-detector-roberta)")
    try:
        y_pred2, y_proba2 = run_detector(
            "Hello-SimpleAI/chatgpt-detector-roberta",
            texts,
            ai_label="ChatGPT",  # this model uses Human/ChatGPT labels
        )
        m2 = evaluate_binary(y_true, y_pred2, y_proba2)
        m2["per_subset"] = per_subset_accuracy(test, y_pred2)
        print(f"  Accuracy: {m2['accuracy']:.4f}  AUC: {m2['auc_roc']:.4f}  "
              f"F1: {m2['f1']:.4f}  FPR: {m2['fpr']:.4f}")
        results["chatgpt_detector_roberta"] = m2
    except Exception as e:
        print(f"  ERROR: {e}")
        results["chatgpt_detector_roberta"] = {"error": str(e)}

    # ── Summary comparison ────────────────────────────────────────────────────
    print("\n── Summary comparison ──")
    print(f"{'Model':<40} {'Acc':>7} {'AUC':>7} {'F1':>7} {'FPR':>7}")
    print("-" * 70)
    # Our framework (from manuscript)
    print(f"{'Our framework (XGBoost + markers)':<40} {'0.9961':>7} {'0.9996':>7} {'0.9925':>7} {'0.0023':>7}")
    for name, m in results.items():
        if "error" not in m:
            print(f"{name:<40} {m['accuracy']:>7.4f} {m.get('auc_roc', 0):>7.4f} "
                  f"{m['f1']:>7.4f} {m['fpr']:>7.4f}")

    payload = {
        "experiment": "E2_offtheshelf_detectors",
        "n_test": int(len(test)),
        "our_framework_reference": {
            "accuracy": 0.9961, "auc_roc": 0.9996, "f1": 0.9925, "fpr": 0.0023
        },
        "detector_results": results,
    }
    out = save_result("offtheshelf_detectors", payload)
    print(f"\nSaved → {out}")
    return payload


if __name__ == "__main__":
    main()
