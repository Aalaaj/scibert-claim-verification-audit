"""
Continue fine-tuning BertClaimDetector on the new, out-of-domain
manually-labeled claims (ground_truth_finetune.csv) to close the
out-of-domain generalization gap found by
scripts/evaluate_bert_typing_ground_truth.py on the 17-paper ground truth
(Accuracy 0.6002, Result F1 0.09 vs. 86.6% macro-F1 on SciCite).

This CONTINUES training from the existing checkpoint (models/claim_detector)
-- it does NOT retrain from scratch, so prior learning from SciCite is
preserved and only nudged, at a low learning rate, toward the construct
your own six-category taxonomy actually uses.

IMPORTANT: this script never reads or writes data/annotations/ground_truth.csv
(the 848-claim, 17-paper set). That file stays 100% held out, so running
scripts/evaluate_bert_typing_ground_truth.py against the resulting checkpoint
afterwards remains a clean, unseen-data before/after comparison.

Input
-----
ground_truth_finetune.csv with columns:
    text, page, paper_name, is_claim, claim_type, confidence
claim_type values are the six original categories, mapped via the same
OLD_TO_NEW_TAXONOMY used throughout this repo (evaluate_bert_typing_ground_truth.py,
inspect_misclassified_examples.py, etc.) -- kept identical here on purpose so
every script agrees on the mapping.

Usage
-----
    python training/finetune_claim_detector.py \
        --input data/annotations/ground_truth_finetune.csv \
        --base_checkpoint models/claim_detector \
        --output_dir models/claim_detector_finetuned \
        --learning_rate 3e-6 \
        --epochs 4

Produces
--------
models/claim_detector_finetuned/                      (new checkpoint; original untouched)
models/claim_detector_finetuned/finetune_val_predictions.csv  (per-example predictions, for inspection)

Next step after this script
----------------------------
    python scripts/evaluate_bert_typing_ground_truth.py --model_path models/claim_detector_finetuned
(or edit that script's model path if it doesn't already take a --model_path flag)
and compare against the original run: Accuracy 0.6002, per-class F1
Method=0.49 / Background=0.74 / Result=0.09, and the confusion matrix in
figures/confusion_matrix_ground_truth.csv.
"""

import argparse
import difflib
import io
import os
import re

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

LABEL_NAMES = ["Method", "Background", "Result"]
LABEL2ID = {name: i for i, name in enumerate(LABEL_NAMES)}

# Identical to the mapping used in evaluate_bert_typing_ground_truth.py and
# inspect_misclassified_examples.py -- do not edit independently in either place.
OLD_TO_NEW_TAXONOMY = {
    "Performance Comparison": "Result",
    "Statistical Claim": "Result",
    "Novelty Claim": "Method",
    "Methodology Claim": "Method",
    "Research Gap": "Background",
    "General Finding": "Background",
}


def read_csv_robust(path: str) -> pd.DataFrame:
    """Read a CSV that should be UTF-8 but may contain stray Windows-1252 bytes
    (e.g. an en dash typed in Excel). Falls back per-byte instead of crashing."""
    raw = open(path, "rb").read()
    text = raw.decode("utf-8", errors="surrogateescape")
    if any(0xDC80 <= ord(c) <= 0xDCFF for c in text):
        text = re.sub(
            r"[\udc80-\udcff]",
            lambda m: bytes([ord(m.group(0)) - 0xDC00]).decode("cp1252", errors="replace"),
            text,
        )
        print("Note: file contained non-UTF-8 bytes; decoded them as Windows-1252.")
    return pd.read_csv(io.StringIO(text))


def drop_near_duplicates(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Within each paper, drop later rows that are >= `threshold` similar to an
    earlier kept row (same sentence extracted twice, abstract vs. conclusion
    restatements, etc.). Prevents copies landing in both train and validation."""
    drop_idx, conflicts = [], []
    for paper, g in df.groupby("paper_name"):
        kept = []  # (index, text, label_name)
        for idx, text, label in zip(g.index, g["text"], g["label_name"]):
            dup = next(
                (
                    k
                    for k in kept
                    if abs(len(k[1]) - len(text)) < 40
                    and difflib.SequenceMatcher(None, k[1], text).ratio() >= threshold
                ),
                None,
            )
            if dup is None:
                kept.append((idx, text, label))
            else:
                drop_idx.append(idx)
                if dup[2] != label:
                    conflicts.append((paper[:30], dup[1][:70], dup[2], label))
    if drop_idx:
        print(f"Dropped {len(drop_idx)} near-duplicate row(s) (similarity >= {threshold}).")
    for paper, text, a, b in conflicts:
        print(f"  WARNING label conflict kept={a} dropped={b} | {paper} | {text}...")
    return df.drop(index=drop_idx).reset_index(drop=True)


def load_and_prepare(
    csv_path: str, seed: int, exclude_papers, dedup_threshold: float, val_papers, val_mode: str
):
    df = read_csv_robust(csv_path)
    before = len(df)

    # Drop papers that are part of the 17-paper evaluation ground truth, so that
    # evaluation stays genuinely untouched (matched by case-insensitive substring).
    if exclude_papers:
        pat = "|".join(re.escape(p) for p in exclude_papers)
        mask = df["paper_name"].str.contains(pat, case=False, regex=True)
        print(
            f"Excluding {int(mask.sum())} row(s) from evaluation-set papers matching {exclude_papers}."
        )
        df = df[~mask].copy()

    # is_claim must be exactly 1 -- drop anything else (e.g. stray labeling
    # typos like "2", which showed up once in the real file).
    bad_is_claim = df[~df["is_claim"].isin([0, 1])]
    if len(bad_is_claim):
        print(
            f"Dropping {len(bad_is_claim)} row(s) with invalid is_claim "
            f"(expected 0/1):\n{bad_is_claim[['paper_name', 'claim_type', 'is_claim']]}"
        )
    df = df[df["is_claim"] == 1].copy()

    unmapped = df[~df["claim_type"].isin(OLD_TO_NEW_TAXONOMY)]
    if len(unmapped):
        raise ValueError(
            f"{len(unmapped)} row(s) have a claim_type outside the known "
            f"six-category taxonomy: {sorted(unmapped['claim_type'].unique().tolist())}"
        )

    df["label_name"] = df["claim_type"].map(OLD_TO_NEW_TAXONOMY)
    df["label"] = df["label_name"].map(LABEL2ID)

    n_before_dedup = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    if len(df) != n_before_dedup:
        print(f"Dropped {n_before_dedup - len(df)} duplicate-text row(s).")
    df = drop_near_duplicates(df, dedup_threshold)

    print(f"Loaded {before} raw rows -> {len(df)} usable claims after cleaning.")
    print("Class distribution:")
    print(df["label_name"].value_counts().to_string())
    print("Papers:")
    print(df["paper_name"].str[:60].value_counts().to_string())

    # Internal validation split (used only for early stopping / checkpoint
    # selection). Default = hold out WHOLE papers, so no sentence from a
    # validation paper is ever seen in training (a random claim-level split
    # leaks paper-specific wording into validation). The thesis benchmark is
    # still the separate 17-paper ground-truth evaluation run afterwards.
    if val_mode == "paper" and val_papers:
        pat = "|".join(re.escape(p) for p in val_papers)
        is_val = df["paper_name"].str.contains(pat, case=False, regex=True)
        if is_val.sum() == 0:
            raise ValueError(f"--val_papers {val_papers} matched no paper in the data.")
        train_df, val_df = df[~is_val], df[is_val]
        missing = set(range(len(LABEL_NAMES))) - set(val_df["label"].unique())
        if missing:
            raise ValueError(
                f"Held-out validation papers lack classes {sorted(missing)}; pick other papers."
            )
        print(
            f"\nPaper-level split: validation papers = {sorted(val_df['paper_name'].str[:40].unique())}"
        )
    else:
        train_df, val_df = train_test_split(
            df, test_size=0.15, random_state=seed, stratify=df["label"]
        )
        print("\nStratified claim-level split (val_mode != paper).")
    print(f"Train: {len(train_df)} | Val: {len(val_df)}")
    print("Train classes:", train_df["label_name"].value_counts().to_dict())
    print("Val classes:  ", val_df["label_name"].value_counts().to_dict())
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


class ClaimDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.encodings = tokenizer(
            list(texts), truncation=True, padding="max_length", max_length=max_length
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


class WeightedLossTrainer(Trainer):
    """Same pattern as the verifier's WeightedLossTrainer (training/train_verifier.py):
    inverse-frequency class weights applied to cross-entropy loss, so Method/Result
    aren't drowned out by whichever class the new extraction happened to favor."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss_fct = torch.nn.CrossEntropyLoss(weight=weight)
        loss = loss_fct(logits.view(-1, logits.shape[-1]), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=str, default="data/annotations/ground_truth_finetune.csv")
    parser.add_argument(
        "--base_checkpoint",
        type=str,
        default="models/claim_detector",
        help="Existing trained checkpoint to CONTINUE fine-tuning from (never from scratch).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/claim_detector_finetuned",
        help="New checkpoint path. The base checkpoint is left untouched.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=3e-6,
        help="Low LR for continued fine-tuning (original training likely used ~2e-5; "
        "going much higher risks catastrophic forgetting of the SciCite-learned signal).",
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--exclude_papers",
        nargs="*",
        default=["Atacama", "storyline", "OncoTraj"],
        help="Case-insensitive substrings of paper names to DROP before training: the papers "
        "that belong to the 17-paper evaluation ground truth. Pass '--exclude_papers' with "
        "no values to disable.",
    )
    parser.add_argument(
        "--dedup_threshold",
        type=float,
        default=0.95,
        help="Drop within-paper near-duplicates at/above this similarity (1.0 = exact only).",
    )
    parser.add_argument(
        "--val_mode",
        choices=["paper", "stratified"],
        default="paper",
        help="paper = hold out whole papers for validation (default); "
        "stratified = random claim-level split as in the first run.",
    )
    parser.add_argument(
        "--val_papers",
        nargs="*",
        default=["Native language identification"],
        help="Case-insensitive paper-name substrings held out for validation (val_mode=paper).",
    )
    args = parser.parse_args()

    if os.path.abspath(args.output_dir) == os.path.abspath(args.base_checkpoint):
        raise SystemExit(
            "--output_dir must differ from --base_checkpoint -- refusing to overwrite "
            "the original checkpoint."
        )
    if not os.path.isdir(args.base_checkpoint):
        raise SystemExit(
            f"Base checkpoint not found at {args.base_checkpoint}. Nothing to fine-tune."
        )

    torch.manual_seed(args.seed)

    train_df, val_df = load_and_prepare(
        args.input,
        args.seed,
        args.exclude_papers,
        args.dedup_threshold,
        args.val_papers,
        args.val_mode,
    )

    print(f"\nLoading tokenizer/model from existing checkpoint: {args.base_checkpoint}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_checkpoint, num_labels=len(LABEL_NAMES)
    )

    train_ds = ClaimDataset(train_df["text"], train_df["label"], tokenizer, args.max_length)
    val_ds = ClaimDataset(val_df["text"], val_df["label"], tokenizer, args.max_length)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(LABEL_NAMES)),
        y=train_df["label"].values,
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float)
    print(
        "\nClass weights (inverse-frequency, computed on train split only): "
        f"{dict(zip(LABEL_NAMES, (round(w, 3) for w in class_weights.tolist())))}"
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=10,
        seed=args.seed,
        report_to="none",
    )

    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        class_weights=class_weights,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print(
        f"\nFine-tuning {args.base_checkpoint} -> {args.output_dir} "
        f"(lr={args.learning_rate}, epochs={args.epochs}, batch_size={args.batch_size})..."
    )
    trainer.train()

    print(f"\nSaving final model + tokenizer to {args.output_dir}")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # Report on the INTERNAL validation split only (new claims, held out from
    # training). This is a sanity check that fine-tuning worked at all -- it
    # is NOT the generalization evidence for the thesis. That comes from
    # running evaluate_bert_typing_ground_truth.py against this checkpoint on
    # the untouched 17-paper/848-claim ground_truth.csv, separately.
    preds = trainer.predict(val_ds)
    y_pred = np.argmax(preds.predictions, axis=-1)
    y_true = val_df["label"].values

    print(
        "\n=== Internal validation report (new-claims val split only; NOT the thesis benchmark) ==="
    )
    print(classification_report(y_true, y_pred, target_names=LABEL_NAMES, digits=3))

    val_df = val_df.copy()
    val_df["predicted_label"] = [LABEL_NAMES[i] for i in y_pred]
    val_out = os.path.join(args.output_dir, "finetune_val_predictions.csv")
    val_df[["text", "paper_name", "label_name", "predicted_label"]].to_csv(val_out, index=False)
    print(f"\nSaved per-example validation predictions to {val_out}")

    print(
        "\n--- Next step ---\n"
        "Evaluate this checkpoint against the UNTOUCHED 848-claim, 17-paper "
        "ground truth for the real before/after comparison the thesis needs:\n\n"
        f"    python scripts/evaluate_bert_typing_ground_truth.py --model_path {args.output_dir}\n\n"
        "(If that script doesn't already accept --model_path, point its model-loading "
        "line at this output_dir instead.) Compare against the original run: "
        "Accuracy 0.6002, Method F1=0.49, Background F1=0.74, Result F1=0.09, and the "
        "confusion matrix in figures/confusion_matrix_ground_truth.csv."
    )


if __name__ == "__main__":
    main()
