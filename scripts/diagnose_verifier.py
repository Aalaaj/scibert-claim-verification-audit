"""
Diagnose the verifier's NEI performance by difficulty tier.

Why this exists
-----------------
Your July 2026 training run scored a suspiciously perfect NEI = 1.00
precision/recall/F1 -- a near-perfect score on the majority class
(366/535 test rows) this early is a classic sign of easy negatives
dominating the metric, not genuine model quality.

The most likely explanation: NEI examples come from two very different
sources of difficulty:

  - "random_negative": claim paired with a TOPICALLY UNRELATED document.
    Trivially separable -- a model can get this right just by detecting
    "these two texts are about completely different things," with no
    real reasoning about evidence sufficiency.
  - "cited_no_evidence": claim paired with a document its source paper
    actually cited, but which doesn't resolve the claim. Much harder --
    the text IS topically related, so the model has to actually reason
    about whether it constitutes sufficient evidence, not just detect
    topical mismatch.

At real inference time (Semantic Scholar retrieval in verifier.py), most
retrieved "irrelevant" results will look like the HARD case (topically
related search hits that don't actually resolve the claim), not the easy
random-negative case. So the number that predicts real-world performance
is the "cited_no_evidence" NEI accuracy, NOT the aggregate NEI accuracy.

This script re-derives the exact same test split used during training
(same seed, same generation logic) with the source tags added, and
reports metrics broken down by tag using the already-trained model --
no retraining needed.

Usage
-----
    python scripts/prepare_scifact_verifier_data.py   # regenerate with tags
    python scripts/diagnose_verifier.py
"""

import sys
from pathlib import Path

import pandas as pd
from datasets import Dataset
from sklearn.metrics import classification_report

sys.path.insert(0, str(Path(__file__).parent.parent))

LABEL_MAP = {"SUPPORT": 0, "CONTRADICT": 1, "NEI": 2}
LABEL_NAMES = ["SUPPORT", "CONTRADICT", "NEI"]


def main():
    dev_path = "data/annotations/verifier_pairs_dev.csv"
    model_path = "./models/verifier"

    dev_df = pd.read_csv(dev_path)
    if "source" not in dev_df.columns:
        raise SystemExit(
            f"'{dev_path}' has no 'source' column -- regenerate it first with "
            f"the updated scripts/prepare_scifact_verifier_data.py "
            f"(same seed, so this reproduces the exact same rows you already "
            f"trained on, just with the diagnostic tag added)."
        )

    dev_df = dev_df.dropna(subset=["claim", "evidence", "label"])
    dev_df["label_id"] = dev_df["label"].map(LABEL_MAP)

    # Reproduce the EXACT same 50/50 dev->validation/test split used during
    # training (see training/dataset.py::prepare_verifier_data), so the test
    # rows here are identical to the ones already reported on.
    dev_dataset = Dataset.from_pandas(
        dev_df[["claim", "evidence", "label_id", "source"]], preserve_index=False
    )
    split = dev_dataset.train_test_split(test_size=0.5, seed=42)
    test_df = split["test"].to_pandas()

    print(f"Test set: {len(test_df)} rows")
    print(f"Source breakdown:\n{test_df['source'].value_counts().to_string()}\n")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    preds = []
    with torch.no_grad():
        for _, row in test_df.iterrows():
            inputs = tokenizer(
                row["claim"],
                row["evidence"],
                return_tensors="pt",
                truncation=True,
                max_length=256,
                padding="max_length",
            ).to(device)
            logits = model(**inputs).logits
            preds.append(int(torch.argmax(logits, dim=-1).item()))

    test_df["pred"] = preds

    print("=" * 60)
    print("OVERALL (should match your training run's test report)")
    print("=" * 60)
    print(
        classification_report(
            test_df["label_id"], test_df["pred"], target_names=LABEL_NAMES, zero_division=0
        )
    )

    print("=" * 60)
    print("NEI performance broken down by difficulty tier")
    print("=" * 60)
    nei_rows = test_df[test_df["label_id"] == LABEL_MAP["NEI"]]
    for source_tag in nei_rows["source"].unique():
        subset = nei_rows[nei_rows["source"] == source_tag]
        correct = (subset["pred"] == LABEL_MAP["NEI"]).sum()
        print(
            f"  source={source_tag:<20} n={len(subset):<5} " f"NEI-recall={correct/len(subset):.3f}"
        )

    print()

if __name__ == "__main__":
    main()
