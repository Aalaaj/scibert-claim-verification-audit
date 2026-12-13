"""
Pull out misclassified examples from the BERT claim-typing model's run on
the 17-paper `ground_truth.csv`, for qualitative inspection -- written to
help explain the SciCite -> real-paper generalization gap found by
scripts/evaluate_bert_typing_ground_truth.py (86.6% SciCite-test accuracy
vs. 60.0% ground_truth accuracy, with Result-class recall collapsing to
0.05).

Reuses the exact same filtering/remapping logic as
evaluate_bert_typing_ground_truth.py so the rows and true labels line up
with that report.

Outputs a CSV with every claim row, its true type, predicted type, model
confidence, and whether it was correct -- sorted so the most confident
WRONG predictions come first (usually the most informative examples: the
model was highly confident and still wrong, versus borderline cases).

Also prints a smaller, readable sample of the misclassified Result-class
rows directly to the console (the class most affected by the gap).

Usage
-----
    python scripts/inspect_misclassified_examples.py
    python scripts/inspect_misclassified_examples.py --true_class Result --n 15
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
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


def main(
    ground_truth_path: str = "data/annotations/ground_truth.csv",
    model_path: str = "./models/claim_detector",
    output_path: str = "data/annotations/misclassified_examples.csv",
    max_length: int = 512,
    batch_size: int = 32,
    true_class: str = None,
    n_console: int = 10,
):
    df = pd.read_csv(ground_truth_path)

    # Same filtering/remapping as evaluate_bert_typing_ground_truth.py
    df = df[df["is_claim"] == 1].dropna(subset=["text", "claim_type"]).copy()
    df["claim_type"] = df["claim_type"].astype(str).str.strip()
    df["true_type"] = df["claim_type"].map(lambda t: OLD_TO_NEW_TAXONOMY.get(t, t))
    df = df[df["true_type"].isin(LABEL_NAMES)].reset_index(drop=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model from {model_path} (device: {device})...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    texts = df["text"].astype(str).tolist()
    pred_types, confidences = [], []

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
            probs = torch.softmax(logits, dim=-1)
            conf, pred_ids = torch.max(probs, dim=-1)
            pred_types.extend(LABEL_NAMES[i] for i in pred_ids.tolist())
            confidences.extend(conf.tolist())

            if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == n_batches:
                print(
                    f"  processed {min((batch_idx + 1) * batch_size, len(texts))}"
                    f"/{len(texts)} rows..."
                )

    df["pred_type"] = pred_types
    df["confidence"] = confidences
    df["correct"] = df["true_type"] == df["pred_type"]

    out_cols = [
        "text",
        "true_type",
        "pred_type",
        "confidence",
        "correct",
        "claim_type",
        "paper_name",
    ]
    misclassified = df[~df["correct"]][out_cols].copy()
    misclassified = misclassified.sort_values("confidence", ascending=False)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    misclassified.to_csv(output_path, index=False)

    print("=" * 60)
    print(
        f"Total claims: {len(df)}  |  Misclassified: {len(misclassified)} "
        f"({len(misclassified) / len(df):.1%})"
    )
    print(f"Full misclassified list saved to: {output_path}")
    print("(sorted by confidence descending -- the top rows are the model's most")
    print(" confident WRONG predictions, usually the most informative to read first)")
    print("=" * 60)

    # Console sample: focus on the class with the worst gap by default (Result),
    # or whatever --true_class was requested.
    focus_class = true_class or "Result"
    sample = misclassified[misclassified["true_type"] == focus_class].head(n_console)

    print(
        f"\nSample of misclassified '{focus_class}' rows (most confident wrong predictions first):\n"
    )
    if sample.empty:
        print(f"  (no misclassified rows found for true_type == '{focus_class}')")
    else:
        for _, row in sample.iterrows():
            text_preview = row["text"][:160] + ("..." if len(row["text"]) > 160 else "")
            print(
                f"- [{row['confidence']:.2f} conf -> predicted {row['pred_type']}] "
                f"(orig label: {row['claim_type']}, paper: {row['paper_name']})"
            )
            print(f'  "{text_preview}"\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ground_truth_path", type=str, default="data/annotations/ground_truth.csv"
    )
    parser.add_argument("--model_path", type=str, default="./models/claim_detector")
    parser.add_argument(
        "--output_path", type=str, default="data/annotations/misclassified_examples.csv"
    )
    parser.add_argument(
        "--true_class",
        type=str,
        default=None,
        choices=LABEL_NAMES,
        help="Which true class to sample misclassified examples from "
        "in the console output (default: Result, the class with "
        "the worst observed gap).",
    )
    parser.add_argument(
        "--n",
        dest="n_console",
        type=int,
        default=10,
        help="How many console examples to print (default: 10).",
    )
    args = parser.parse_args()

    main(
        ground_truth_path=args.ground_truth_path,
        model_path=args.model_path,
        output_path=args.output_path,
        true_class=args.true_class,
        n_console=args.n_console,
    )
