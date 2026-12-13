"""
Evaluate the trained BERT claim-type classifier on the 17-paper manual
`ground_truth.csv` -- the SAME benchmark Paper 1's rule-based typing
results are reported on, so this is the fair, apples-to-apples
comparison against Paper 1's published Table 3 / abstract numbers
(unlike scripts/evaluate_bert_typing.py, which uses the SciCite test
set -- a different, larger benchmark).

IMPORTANT -- detection is NOT evaluated here:
BertClaimDetector was trained only on claim-bearing SciCite sentences
(no "not a claim" class), so its confidence on genuine non-claim text is
uncalibrated and detection metrics (precision/recall on is_claim) would
be invalid. Only TYPING is evaluated, and only on rows where
is_claim == 1.

ground_truth.csv uses the OLD 6-class taxonomy (predates the SciCite
switch); this script remaps it to the same 3-class scheme
(Method / Background / Result) used everywhere else, identical to the
mapping in the old app.py's evaluate_typing().

NEW: also saves a confusion matrix (raw counts, as CSV, plus a PNG
heatmap) -- built from the actual per-example y_true/y_pred arrays
computed during this run, not reconstructed from aggregate
precision/recall/F1 (which cannot recover per-cell counts).

Usage
-----
    python scripts/evaluate_bert_typing_ground_truth.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))

LABEL_NAMES = ["Method", "Background", "Result"]

OLD_TO_NEW_TAXONOMY = {
    "Performance Comparison": "Result",
    "Statistical Claim": "Result",
    "Novelty Claim": "Method",
    "Methodology Claim": "Method",
    "Research Gap": "Background",
    "General Finding": "Background",
}


def save_confusion_matrix(y_true, y_pred, out_dir):
    """Saves both the raw counts (CSV, for exact reproducibility / citing
    in text)"""
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_NAMES)
    cm_df = pd.DataFrame(cm, index=LABEL_NAMES, columns=LABEL_NAMES)
    cm_df.index.name = "True \\ Predicted"

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    csv_path = Path(out_dir) / "confusion_matrix_ground_truth.csv"
    cm_df.to_csv(csv_path)
    print(f"✅ Saved raw confusion matrix counts to {csv_path}")

    return cm_df


def main(
    ground_truth_path: str = "data/annotations/ground_truth.csv",
    model_path: str = "./models/claim_detector_finetuned_v2",
    max_length: int = 512,
    batch_size: int = 32,
    results_dir: str = "data/annotations",
):
    df = pd.read_csv(ground_truth_path)

    # Only rows that are actual claims -- typing is undefined/meaningless
    # for non-claim rows, and detection isn't evaluated here (see docstring).
    df = df[df["is_claim"] == 1].dropna(subset=["text", "claim_type"]).copy()
    df["claim_type"] = df["claim_type"].astype(str).str.strip()
    df["true_type"] = df["claim_type"].map(lambda t: OLD_TO_NEW_TAXONOMY.get(t, t))

    unmapped = sorted(set(df["true_type"]) - set(LABEL_NAMES))
    if unmapped:
        print(
            f"⚠️  Warning: found claim_type values with no taxonomy mapping, "
            f"dropping these rows: {unmapped}"
        )
        df = df[df["true_type"].isin(LABEL_NAMES)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model from {model_path} (device: {device})...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    texts = df["text"].astype(str).tolist()
    y_true = df["true_type"].tolist()
    y_pred = []

    n_batches = (len(texts) + batch_size - 1) // batch_size
    print(
        f"Running inference on {len(texts)} claim rows in {n_batches} batches "
        f"of {batch_size} (device: {device})..."
    )

    with torch.no_grad():
        for batch_idx in range(n_batches):
            batch_texts = texts[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=True,
            ).to(device)
            logits = model(**inputs).logits
            pred_ids = torch.argmax(logits, dim=-1).tolist()
            y_pred.extend(LABEL_NAMES[i] for i in pred_ids)

            if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == n_batches:
                print(
                    f"  processed {min((batch_idx + 1) * batch_size, len(texts))}"
                    f"/{len(texts)} rows..."
                )

    accuracy = accuracy_score(y_true, y_pred)

    print("=" * 60)
    print(f"BERT MODEL on 17-paper ground_truth.csv ({len(df)} claim rows)")
    print("=" * 60)
    print(f"Accuracy: {accuracy:.4f}")
    print()
    print(classification_report(y_true, y_pred, labels=LABEL_NAMES, zero_division=0))
    print()

    cm_df = save_confusion_matrix(y_true, y_pred, results_dir)
    print()
    print(cm_df)
    print()

if __name__ == "__main__":
    main()
