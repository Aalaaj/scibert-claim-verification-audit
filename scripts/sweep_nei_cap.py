"""
Sensitivity sweep: the NEI rebalancing cap (random_negative_cap_multiplier).

The paper caps the easy `random_negative` NEI pairs at 2x the number of
`cited_no_evidence` pairs in the TRAIN split (training/dataset.py).
This script retrains the verifier with other multipliers and reports, for
each, the metrics the paper's claims rest on:

    cap = 1x, 2x (paper), 4x, and "none" (no rebalancing)

For every (cap, seed) run it reports on the SAME held-out test split used in
the paper (SciFact dev, 50/50 split, seed 42 -- built by prepare_verifier_data):
    - NEI recall on `cited_no_evidence` (hard tier)   <- headline metric
    - NEI recall on `random_negative`   (easy tier)
    - SUPPORT F1, CONTRADICT F1, macro F1, accuracy

Everything else is held constant and identical to training/train_verifier.py
(SciBERT, 3 epochs, batch 8, lr 2e-5, warmup 500, weight decay 0.01,
inverse-frequency class weights recomputed from each rebalanced train set,
early stopping patience 2, best model by weighted F1).

Run from the repo root (Colab/GPU recommended; each run ~ one normal verifier
training run, so 4 caps x 3 seeds = 12 runs; use --seeds 42 for a quick pass):

    python scripts/sweep_nei_cap.py
    python scripts/sweep_nei_cap.py --caps 1 2 4 none --seeds 42 43 44

Outputs (in --out_dir, default sensitivity_nei_cap/):
    nei_cap_sweep_runs.csv       one row per (cap, seed)
    nei_cap_sweep_summary.csv    mean +/- std per cap
    fig_nei_cap_sweep.png
Model checkpoints are deleted after each run to save disk.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    TrainingArguments,
    set_seed,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.dataset import prepare_verifier_data  # noqa: E402
from training.train_verifier import (  # noqa: E402
    WeightedLossTrainer,
    compute_metrics,
    tokenize_function,
)

LABEL_NAMES = ["SUPPORT", "CONTRADICT", "NEI"]
NO_CAP = 1e9  # larger than any realistic ratio -> cap never binds -> no rebalancing


def parse_cap(s):
    return NO_CAP if str(s).lower() in {"none", "inf", "nocap"} else float(s)


def cap_label(c):
    return "none" if c >= NO_CAP else f"{c:g}x"


def run_one(cap, seed, args, tokenizer_name):
    set_seed(seed)
    out_dir = Path(args.out_dir) / f"tmp_cap{cap_label(cap)}_seed{seed}"

    dataset = prepare_verifier_data(
        args.train_path, args.dev_path, random_negative_cap_multiplier=cap, seed=seed
    )
    # NOTE: the validation/test split inside prepare_verifier_data uses a fixed
    # seed=42, so every run is evaluated on the identical test rows.

    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        tokenizer_name, num_labels=3, use_safetensors=True, ignore_mismatched_sizes=True
    )
    tokenized = dataset.map(
        lambda x: tokenize_function(x, tok, max_length=args.max_length), batched=True
    )

    train_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        warmup_steps=500,
        weight_decay=0.01,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
        greater_is_better=True,
        learning_rate=args.learning_rate,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=seed,
    )

    counts = np.bincount(np.array(tokenized["train"]["label"]), minlength=3)
    weights = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float)

    trainer = WeightedLossTrainer(
        model=model,
        args=train_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        class_weights=weights,
    )
    trainer.train()

    pred = trainer.predict(tokenized["test"])
    y_pred = np.argmax(pred.predictions, axis=1)
    y_true = pred.label_ids
    sources = np.array(tokenized["test"]["source"])

    nei = LABEL_NAMES.index("NEI")

    def nei_recall(tag):
        m = (y_true == nei) & (sources == tag)
        return float((y_pred[m] == nei).mean()) if m.any() else float("nan"), int(m.sum())

    hard, n_hard = nei_recall("cited_no_evidence")
    easy, n_easy = nei_recall("random_negative")
    f1s = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)

    row = dict(
        cap=cap_label(cap),
        seed=seed,
        n_train=len(tokenized["train"]),
        train_random_negative=int(
            (np.array(tokenized["train"]["source"]) == "random_negative").sum()
        ),
        nei_recall_cited_no_evidence=round(hard, 4),
        n_cited_no_evidence=n_hard,
        nei_recall_random_negative=round(easy, 4),
        n_random_negative=n_easy,
        support_f1=round(float(f1s[0]), 4),
        contradict_f1=round(float(f1s[1]), 4),
        nei_f1=round(float(f1s[2]), 4),
        macro_f1=round(float(f1_score(y_true, y_pred, average="macro")), 4),
        accuracy=round(float(accuracy_score(y_true, y_pred)), 4),
    )
    print("RESULT", row)

    shutil.rmtree(out_dir, ignore_errors=True)  # free disk (Colab)
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", nargs="+", default=["1", "2", "4", "none"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--train_path", default="data/annotations/verifier_pairs_train.csv")
    ap.add_argument("--dev_path", default="data/annotations/verifier_pairs_dev.csv")
    ap.add_argument("--model_name", default="allenai/scibert_scivocab_uncased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--learning_rate", type=float, default=2e-5)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--out_dir", default="sensitivity_nei_cap")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    runs_path = Path(args.out_dir) / "nei_cap_sweep_runs.csv"
    rows = pd.read_csv(runs_path).to_dict("records") if runs_path.exists() else []
    done = {(r["cap"], r["seed"]) for r in rows}  # resume after a Colab disconnect

    for cap in map(parse_cap, args.caps):
        for seed in args.seeds:
            if (cap_label(cap), seed) in done:
                print(f"skip cap={cap_label(cap)} seed={seed} (already done)")
                continue
            print(f"\n===== cap={cap_label(cap)}  seed={seed} =====")
            rows.append(run_one(cap, seed, args, args.model_name))
            pd.DataFrame(rows).to_csv(runs_path, index=False)  # save after every run

    df = pd.DataFrame(rows)
    order = [cap_label(parse_cap(c)) for c in args.caps]
    metrics = [
        "nei_recall_cited_no_evidence",
        "nei_recall_random_negative",
        "support_f1",
        "contradict_f1",
        "macro_f1",
        "accuracy",
    ]
    g = df.groupby("cap")[metrics].agg(["mean", "std"]).round(3).reindex(order)
    g.to_csv(Path(args.out_dir) / "nei_cap_sweep_summary.csv")
    print("\n", g.to_string())

    try:
        import matplotlib.pyplot as plt

        agg = df.groupby("cap")[["nei_recall_cited_no_evidence", "nei_recall_random_negative"]]
        mean, std = agg.mean().reindex(order), agg.std().reindex(order).fillna(0)
        x = np.arange(len(order))
        w = 0.35
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        ax.bar(
            x - w / 2,
            mean["nei_recall_random_negative"],
            w,
            yerr=std["nei_recall_random_negative"],
            label="Easy tier (random_negative)",
            color="#4C72B0",
            capsize=3,
        )
        ax.bar(
            x + w / 2,
            mean["nei_recall_cited_no_evidence"],
            w,
            yerr=std["nei_recall_cited_no_evidence"],
            label="Hard tier (cited_no_evidence)",
            color="#55A868",
            capsize=3,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(
            ["no cap" if o == "none" else f"{o} cited_no_evidence" for o in order], fontsize=9
        )
        ax.set_xlabel("Cap on random_negative NEI pairs in training")
        ax.set_ylabel("NEI recall")
        ax.set_ylim(0, 1.12)
        ax.set_title("Sensitivity of Verifier NEI Recall to the Rebalancing Cap")
        ax.legend(loc="lower center", fontsize=9, ncol=1)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(Path(args.out_dir) / "fig_nei_cap_sweep.png", dpi=150, bbox_inches="tight")
        print("Saved figure.")
    except Exception as e:
        print("Figure skipped:", e)


if __name__ == "__main__":
    main()
