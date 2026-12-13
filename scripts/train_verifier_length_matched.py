"""
Retrain the verifier with length-matched NEI evidence and evaluate it under the same controls
as scripts/length_matched_nei_eval.py.

Why
---
The original verifier separates NEI from SUPPORT/CONTRADICT largely by evidence length
(NEI evidence ~69 words, SUPPORT/CONTRADICT ~31 words). This script removes that shortcut
from TRAINING: every NEI pair's evidence is replaced by 1-2 sentences of the same abstract whose
length is drawn from the distribution of annotated (SUPPORT/CONTRADICT) evidence in the same
split. Everything else is identical to training/train_verifier.py: same SciBERT checkpoint,
same pair tokenisation, same NEI rebalancing cap, same class-weighted loss, same early stopping.

Then the retrained model is scored on the held-out 535-pair test half under four conditions
(original / nei_matched / nei_matched_hard / annot_padded), exactly as in the diagnostic script.

Usage (repository root; use the SAME hyper-parameters as the model reported in the paper)
------------------------------------------------------------------------------------------
    python scripts/train_verifier_length_matched.py --seeds 42 --epochs 3 --batch_size 8 --lr 2e-5

    # three seeds (mean +- SD)
    python scripts/train_verifier_length_matched.py --seeds 42 43 44 --epochs 3 --batch_size 8 --lr 2e-5

    # check only how the training data is built (no GPU, no model)
    python scripts/train_verifier_length_matched.py --build_only

    # alternative: keep half of the NEI pairs in their original format
    python scripts/train_verifier_length_matched.py --nei_format mixed

Outputs
-------
    models/verifier_length_matched_seed<N>/        trained model (one per seed)
    sensitivity_nei_format/retrained/              summary.csv, summary.md, predictions per seed/condition,
                                                   train_pairs_length_matched.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from length_matched_nei_eval import (  # noqa: E402
    LABELS,
    build_lookups,
    construct,
    load_jsonl,
    nwords,
    pick_matched,
    score,
)

NEI = 2


def rematch_nei(df, first3, docs, rng, nei_format):
    """Replace NEI evidence by length-matched sentences from the same abstract."""
    sc_len = df.loc[df.label != NEI, "evidence"].map(nwords).to_numpy()
    out, unlinked = [], 0
    for r in df.itertuples():
        ev = r.evidence
        if r.label == NEI:
            if nei_format == "mixed" and rng.random() < 0.5:
                pass  # keep the original format for this pair
            else:
                doc_id = first3.get(str(r.evidence).strip())
                if doc_id is None:
                    unlinked += 1
                    continue  # cannot be rebuilt; drop rather than keep the shortcut
                ev = pick_matched(docs[doc_id], float(rng.choice(sc_len)), r.claim, rng)
        out.append({"claim": r.claim, "evidence": ev, "label": r.label, "source": r.source})
    return pd.DataFrame(out), unlinked


def length_auc(df):
    return roc_auc_score((df.label == NEI).astype(int), df.evidence.map(nwords))


def build_training_data(args, seed):
    from training.dataset import prepare_verifier_data

    ds = prepare_verifier_data(args.train_csv, args.dev_csv)  # same cap and 50/50 split as the paper
    sd = Path(args.scifact_dir)
    claims = load_jsonl(sd / "claims_train.jsonl") + load_jsonl(sd / "claims_dev.jsonl")
    docs, first3, annotated = build_lookups(load_jsonl(sd / "corpus.jsonl"), claims)

    rng = np.random.default_rng(seed)
    train0, val0 = ds["train"].to_pandas(), ds["validation"].to_pandas()
    test = ds["test"].to_pandas()
    train, u1 = rematch_nei(train0, first3, docs, rng, args.nei_format)
    val, u2 = rematch_nei(val0, first3, docs, rng, args.nei_format)
    print(f"[seed {seed}] train {len(train0)} -> {len(train)} pairs (dropped {u1} unlinked NEI); "
          f"validation {len(val0)} -> {len(val)} (dropped {u2})")
    print(f"[seed {seed}] length AUC (NEI vs rest): train {length_auc(train0):.3f} -> {length_auc(train):.3f}; "
          f"validation {length_auc(val0):.3f} -> {length_auc(val):.3f}")
    print(f"[seed {seed}] mean words  NEI {train.loc[train.label == NEI, 'evidence'].map(nwords).mean():.1f}  "
          f"SUPPORT/CONTRADICT {train.loc[train.label != NEI, 'evidence'].map(nwords).mean():.1f}")
    return train, val, test, docs, first3, annotated


def run_seed(seed, args, out):
    import torch
    from datasets import Dataset, DatasetDict
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              EarlyStoppingCallback, TrainingArguments)
    from training.train_verifier import WeightedLossTrainer, compute_metrics, tokenize_function

    train, val, test, docs, first3, annotated = build_training_data(args, seed)
    train.to_csv(out / f"train_pairs_length_matched_seed{seed}.csv", index=False)

    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=3, ignore_mismatched_sizes=True)

    cols = ["claim", "evidence", "label"]
    dsd = DatasetDict({
        "train": Dataset.from_pandas(train[cols], preserve_index=False),
        "validation": Dataset.from_pandas(val[cols], preserve_index=False),
    })
    dsd = dsd.map(lambda x: tokenize_function(x, tok, max_length=args.max_length), batched=True)

    labels = np.array(dsd["train"]["label"])
    counts = np.bincount(labels, minlength=3)
    weights = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float)
    print(f"[seed {seed}] class weights (SUPPORT/CONTRADICT/NEI): {weights.tolist()}")

    model_dir = ROOT / "models" / f"verifier_length_matched_seed{seed}"
    targs = TrainingArguments(
        output_dir=str(model_dir), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        warmup_steps=500, weight_decay=0.01, logging_steps=50,
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="f1_weighted", greater_is_better=True,
        learning_rate=args.lr, fp16=torch.cuda.is_available(), report_to="none", seed=seed,
    )
    trainer = WeightedLossTrainer(
        model=model, args=targs, train_dataset=dsd["train"], eval_dataset=dsd["validation"],
        compute_metrics=compute_metrics, callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        class_weights=weights,
    )
    trainer.train()
    trainer.save_model(str(model_dir))
    tok.save_pretrained(str(model_dir))

    # ---- evaluation on the held-out test half under the four conditions ----
    test = test.copy()
    test["label_name"] = test["label"].map(dict(enumerate(LABELS)))
    df = construct(test, docs, first3, annotated, seed)
    model.eval()
    dev = next(model.parameters()).device

    @torch.no_grad()
    def predict(claims, evidences):
        res = []
        for i in range(0, len(claims), 32):
            enc = tok(list(claims[i:i + 32]), list(evidences[i:i + 32]), truncation=True,
                      padding=True, max_length=args.max_length, return_tensors="pt").to(dev)
            res.append(model(**enc).logits.argmax(-1).cpu().numpy())
        return np.concatenate(res)

    conditions = {"original": "evidence_original", "nei_matched": "evidence_matched",
                  "nei_matched_hard": "evidence_matched_hard", "annot_padded": "evidence_padded"}
    rows = []
    for name, col in conditions.items():
        r = score(df, col, predict, out / f"predictions_seed{seed}_{name}")
        r.update(condition=name, seed=seed)
        rows.append(r)
        print(f"[seed {seed}] {name:18s} acc={r['accuracy']:.3f} macroF1={r['macro_f1']:.3f} "
              f"NEI recall cited={r['NEI_recall_cited_no_evidence']:.3f} random={r['NEI_recall_random_negative']:.3f} "
              f"S/C->NEI={r['SC_predicted_NEI_rate']:.3f}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_csv", default="data/annotations/verifier_pairs_train.csv")
    ap.add_argument("--dev_csv", default="data/annotations/verifier_pairs_dev.csv")
    ap.add_argument("--scifact_dir", default="data/scifact/data")
    ap.add_argument("--model_name", default="allenai/scibert_scivocab_uncased")
    ap.add_argument("--out_dir", default="sensitivity_nei_format/retrained")
    ap.add_argument("--nei_format", choices=["matched", "mixed"], default="matched",
                    help="matched: all NEI evidence length-matched; mixed: half original, half matched")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--build_only", action="store_true", help="only build and inspect the training data")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.build_only:
        train, *_ = build_training_data(args, args.seeds[0])
        train.to_csv(out / "train_pairs_length_matched.csv", index=False)
        print(f"Wrote {out / 'train_pairs_length_matched.csv'}")
        return

    rows = []
    for s in args.seeds:
        rows += run_seed(s, args, out)
    res = pd.DataFrame(rows)
    res.to_csv(out / "all_runs.csv", index=False)

    metrics = ["accuracy", "macro_f1", "NEI_recall_cited_no_evidence", "NEI_recall_random_negative",
               "SUPPORT_f1", "CONTRADICT_f1", "SC_predicted_NEI_rate", "length_AUC_NEI_vs_rest"]
    g = res.groupby("condition", sort=False)[metrics]
    mean, sd = g.mean(), g.std(ddof=1) if len(args.seeds) > 1 else None
    summ = mean.round(3).astype(str)
    if sd is not None:
        summ = (mean.round(3).astype(str) + " ± " + sd.round(3).astype(str))
    summ.to_csv(out / "summary.csv")
    md = ["| condition | " + " | ".join(metrics) + " |", "|" + "---|" * (len(metrics) + 1)]
    for idx, row in summ.iterrows():
        md.append("| " + idx + " | " + " | ".join(row.tolist()) + " |")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + "\n".join(md))
    print(f"\nWrote results to {out}/")


if __name__ == "__main__":
    main()
