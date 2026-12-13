"""Train a verifier model for claim verification (SUPPORT/CONTRADICT/NEI)"""

from torch.nn import CrossEntropyLoss
import torch
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score, classification_report
import argparse
import sys
from pathlib import Path

# Support running this file directly (python training/train_verifier.py)
# as well as as a module (python -m training.train_verifier) -- the bare
# relative import below only works in the latter case.
try:
    from .dataset import prepare_verifier_data
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from training.dataset import prepare_verifier_data


def compute_metrics(eval_pred):
    """Calculate evaluation metrics for 3-class classification"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_macro": f1_score(labels, predictions, average="macro"),
        "f1_weighted": f1_score(labels, predictions, average="weighted"),
    }


def tokenize_function(examples, tokenizer, max_length=256):
    """
    Tokenize (claim, evidence) as a sentence PAIR, not a single string.
    This is the key fix vs. the old version: the model needs to see both
    the claim and the candidate evidence sentence(s) to have any chance
    of predicting SUPPORT / CONTRADICT / NEI correctly, since the label
    is a property of the (claim, evidence) relationship, not of the
    claim in isolation.
    """
    return tokenizer(
        examples["claim"],
        examples["evidence"],
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )


class WeightedLossTrainer(Trainer):
    """
    Trainer that applies inverse-frequency class weights to the loss.
    Even after dataset.py's random_negative cap, NEI is still the largest
    class and CONTRADICT the smallest -- this keeps the loss from just
    learning "predict NEI/SUPPORT, ignore CONTRADICT."
    """

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss_fct = CrossEntropyLoss(weight=weight)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def train_verifier(
    train_path: str = "data/annotations/verifier_pairs_train.csv",
    dev_path: str = "data/annotations/verifier_pairs_dev.csv",
    model_name: str = "allenai/scibert_scivocab_uncased",
    output_dir: str = "./models/verifier",
    num_labels: int = 3,  # SUPPORT, CONTRADICT, NEI
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    max_length: int = 256,
):
    """
    Train the Paper-2 entailment verifier.

    Requires paired data generated first with:
        python scripts/prepare_scifact_verifier_data.py
    """
    print("🚀 Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels, ignore_mismatched_sizes=True
    )

    print("📊 Loading data...")
    dataset = prepare_verifier_data(train_path, dev_path)

    # Tokenize
    tokenized_datasets = dataset.map(
        lambda x: tokenize_function(x, tokenizer, max_length=max_length), batched=True
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=500,
        weight_decay=0.01,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
        greater_is_better=True,
        learning_rate=learning_rate,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    # Class weights, computed from the (rebalanced) train split
    train_labels = np.array(tokenized_datasets["train"]["label"])
    class_counts = np.bincount(train_labels, minlength=num_labels)
    class_weights = torch.tensor(
        class_counts.sum() / (num_labels * class_counts), dtype=torch.float
    )
    print(f"⚖️  Class weights (SUPPORT/CONTRADICT/NEI): {class_weights.tolist()}")

    # Trainer
    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        class_weights=class_weights,
    )

    print("🏋️ Starting verifier training...")
    trainer.train()

    print("💾 Saving verifier model...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Evaluate on test set
    print("📈 Evaluating on test set...")
    test_results = trainer.evaluate(tokenized_datasets["test"])
    print(f"Test Results: {test_results}")

    # Detailed classification report
    print("\n📊 Detailed Classification Report:")
    predictions = trainer.predict(tokenized_datasets["test"])
    pred_labels = np.argmax(predictions.predictions, axis=1)
    true_labels = predictions.label_ids

    target_names = ["SUPPORT", "CONTRADICT", "NEI"]
    print(classification_report(true_labels, pred_labels, target_names=target_names))

    print(f"✅ Verifier training complete! Model saved to {output_dir}")
    return trainer


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train_path",
        type=str,
        default="data/annotations/verifier_pairs_train.csv",
        help="CSV with columns: claim, evidence, label "
        "(from scripts/prepare_scifact_verifier_data.py)",
    )
    parser.add_argument("--dev_path", type=str, default="data/annotations/verifier_pairs_dev.csv")
    parser.add_argument("--model_name", type=str, default="allenai/scibert_scivocab_uncased")
    parser.add_argument("--output_dir", type=str, default="./models/verifier")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=256)
    args = parser.parse_args()

    train_verifier(
        train_path=args.train_path,
        dev_path=args.dev_path,
        model_name=args.model_name,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
