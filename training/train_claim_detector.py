"""Fine-tune BERT for claim detection"""

import torch
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score
import argparse
import os

""" from dataset import prepare_claim_detection_data
 """
import sys
from pathlib import Path

# Support running this file directly (python training/train_claim_detector.py)
# as well as as a module (python -m training.train_claim_detector) -- same
# pattern already used in train_verifier.py.
try:
    from .dataset import prepare_claim_detection_data
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from training.dataset import prepare_claim_detection_data


def compute_metrics(eval_pred):
    """Calculate evaluation metrics"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="weighted"),
    }


def tokenize_function(examples, tokenizer, max_length=512):
    """Tokenize text for BERT input"""
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )


def train_claim_detector(
    train_path: str = "data/annotations/scicite_train.csv",
    dev_path: str = "data/annotations/scicite_dev.csv",
    test_path: str = "data/annotations/scicite_test.csv",
    model_name: str = "allenai/scibert_scivocab_uncased",
    output_dir: str = "./models/claim_detector",
    num_labels: int = 3,  # SciCite: Method, Background, Result
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
):
    """Main training function"""

    print("🚀 Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels, ignore_mismatched_sizes=True
    )

    print("📊 Loading data...")
    dataset = prepare_claim_detection_data(train_path, dev_path, test_path)

    # Tokenize
    tokenized_datasets = dataset.map(lambda x: tokenize_function(x, tokenizer), batched=True)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        learning_rate=learning_rate,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("🏋️ Starting training...")
    trainer.train()

    print("💾 Saving model...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Evaluate on test set
    print("📈 Evaluating on test set...")
    test_results = trainer.evaluate(tokenized_datasets["test"])
    print(f"Test Results: {test_results}")

    print(f"✅ Fine-tuning complete! Model saved to {output_dir}")
    return trainer


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train_path",
        type=str,
        default="data/annotations/scicite_train.csv",
        help="CSV with columns: text, label " "(from scripts/prepare_scicite_data.py)",
    )
    parser.add_argument("--dev_path", type=str, default="data/annotations/scicite_dev.csv")
    parser.add_argument("--test_path", type=str, default="data/annotations/scicite_test.csv")
    parser.add_argument("--model_name", type=str, default="allenai/scibert_scivocab_uncased")
    parser.add_argument("--output_dir", type=str, default="./models/claim_detector")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    train_claim_detector(
        train_path=args.train_path,
        dev_path=args.dev_path,
        test_path=args.test_path,
        model_name=args.model_name,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
