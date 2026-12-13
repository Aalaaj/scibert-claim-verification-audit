"""
Get the trained BERT claim-type classifier's per-class breakdown on
SciCite's test set (precision, recall and F1 per class, not just the aggregate
accuracy/weighted-F1 that training/train_claim_detector.py's own
Trainer.evaluate() call prints).

Usage
-----
    python scripts/evaluate_bert_typing.py
"""

import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))

LABEL_NAMES = ["Method", "Background", "Result"]  # matches label ids 0/1/2


def main(
    test_path: str = "data/annotations/scicite_test.csv",
    model_path: str = "./models/claim_detector",
    max_length: int = 512,
    batch_size: int = 32,
):
    df = pd.read_csv(test_path).dropna(subset=["text", "label"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model from {model_path} (device: {device})...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    texts = df["text"].astype(str).tolist()
    y_true = [LABEL_NAMES[int(l)] for l in df["label"]]
    y_pred = []

    n_batches = (len(texts) + batch_size - 1) // batch_size
    print(
        f"Running inference on {len(texts)} rows in {n_batches} batches "
        f"of {batch_size} (device: {device})..."
    )

    with torch.no_grad():
        for batch_idx in range(n_batches):
            batch_texts = texts[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            # padding=True (dynamic, to the longest item in THIS batch) instead
            # of padding="max_length" (always 512) -- mathematically identical
            # results (attention_mask masks the padding either way), just far
            # less wasted compute, especially since SciCite sentences are much
            # shorter than 512 tokens. Batching itself (vs. one row at a time)
            # is the bigger win on CPU -- far less per-call Python/model overhead.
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
    print(f"BERT MODEL on SciCite test set ({len(df)} rows)")
    print("=" * 60)
    print(f"Accuracy: {accuracy:.4f}")
    print()
    print(classification_report(y_true, y_pred, labels=LABEL_NAMES, zero_division=0))
    print()


if __name__ == "__main__":
    main()
