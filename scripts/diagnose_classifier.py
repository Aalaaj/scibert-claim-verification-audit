"""
Diagnose the claim-type classifier's real-world performance gap.

Why this exists
-----------------
This is the classifier-side counterpart to scripts/diagnose_verifier.py.
The same pattern shows up here: an aggregate metric that looks strong
hides a collapse on the class that matters most.

  - scripts/evaluate_bert_typing.py reports ~86% accuracy on the SciCite
    TEST split -- but SciCite's own label distribution is imbalanced
    (Background ~59%, Method ~28%, Result ~13% of scicite_train.csv), so
    a model that leans toward the majority class still scores well in
    aggregate on a similarly-imbalanced test split.
  - scripts/evaluate_bert_typing_ground_truth.py runs the SAME model on
    the 17-paper ground_truth.csv (a different, non-SciCite distribution)
    and finds accuracy drops to ~60%, with Result-class recall collapsing
    (per scripts/inspect_misclassified_examples.py's docstring: ~0.05).
    data/annotations/misclassified_examples.csv shows the direction of
    the errors: Result is being predicted as Background or Method almost
    every time it's wrong -- consistent with a model that defaults to
    the majority training class under domain shift, not one that's
    randomly confused.

This script reproduces both numbers side by side in one run and adds the
per-class confusion breakdown, so you get the "aggregate vs. honest
estimate" comparison directly instead of piecing it together from two
separate scripts' console output.

Usage
-----
    python scripts/diagnose_classifier.py
"""

import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))

LABEL_NAMES = ["Method", "Background", "Result"]  # matches label ids 0/1/2

OLD_TO_NEW_TAXONOMY = {
    "Performance Comparison": "Result",
    "Statistical Claim": "Result",
    "Novelty Claim": "Method",
    "Methodology Claim": "Method",
    "Research Gap": "Background",
    "General Finding": "Background",
}


def _predict(texts, tokenizer, model, device, max_length=512, batch_size=32):
    preds, confidences = [], []
    n_batches = (len(texts) + batch_size - 1) // batch_size
    with torch.no_grad():
        for i in range(n_batches):
            batch = texts[i * batch_size : (i + 1) * batch_size]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=True,
            ).to(device)
            probs = torch.softmax(model(**inputs).logits, dim=-1)
            conf, idx = torch.max(probs, dim=-1)
            preds.extend(LABEL_NAMES[i] for i in idx.tolist())
            confidences.extend(conf.tolist())
    return preds, confidences


def main(
    scicite_test_path: str = "data/annotations/scicite_test.csv",
    ground_truth_path: str = "data/annotations/ground_truth.csv",
    model_path: str = "./models/claim_detector",
    max_length: int = 512,
    batch_size: int = 32,
):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model from {model_path} (device: {device})...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    # ---- Tier 1: in-domain (SciCite test split) ----------------------
    sc = pd.read_csv(scicite_test_path).dropna(subset=["text", "label"])
    sc_true = [LABEL_NAMES[int(l)] for l in sc["label"]]
    sc_pred, _ = _predict(
        sc["text"].astype(str).tolist(), tokenizer, model, device, max_length, batch_size
    )

    print("=" * 60)
    print(f"TIER 1 -- in-domain: SciCite test set ({len(sc)} rows)")
    print("=" * 60)
    print(classification_report(sc_true, sc_pred, labels=LABEL_NAMES, zero_division=0))

    # ---- Tier 2: out-of-domain (17-paper ground truth) ----------------
    gt = pd.read_csv(ground_truth_path)
    gt = gt[gt["is_claim"] == 1].dropna(subset=["text", "claim_type"]).copy()
    gt["claim_type"] = gt["claim_type"].astype(str).str.strip()
    gt["true_type"] = gt["claim_type"].map(lambda t: OLD_TO_NEW_TAXONOMY.get(t, t))
    gt = gt[gt["true_type"].isin(LABEL_NAMES)].reset_index(drop=True)

    gt_pred, gt_conf = _predict(
        gt["text"].astype(str).tolist(), tokenizer, model, device, max_length, batch_size
    )
    gt["pred_type"] = gt_pred
    gt["confidence"] = gt_conf

    print("=" * 60)
    print(f"TIER 2 -- out-of-domain: 17-paper ground_truth.csv ({len(gt)} claim rows)")
    print("(this is the honest real-world estimate -- your thesis papers won't")
    print(" look like SciCite's training distribution)")
    print("=" * 60)
    print(
        classification_report(gt["true_type"], gt["pred_type"], labels=LABEL_NAMES, zero_division=0)
    )

    print("=" * 60)
    print("Confusion matrix, Tier 2 (rows = true, cols = predicted)")
    print("=" * 60)
    cm = confusion_matrix(gt["true_type"], gt["pred_type"], labels=LABEL_NAMES)
    header = " " * 14 + "".join(f"{n:>12}" for n in LABEL_NAMES)
    print(header)
    for name, row in zip(LABEL_NAMES, cm):
        print(f"{name:<14}" + "".join(f"{v:>12}" for v in row))

    print()

if __name__ == "__main__":
    main()
