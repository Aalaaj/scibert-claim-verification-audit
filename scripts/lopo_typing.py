"""Leave-one-paper-out continued fine-tuning of the claim-typing model.
Run from the repo root (GPU recommended, ~5 min/fold on a Colab T4):
  python scripts/lopo_typing.py --base_checkpoint models/claim_detector
Settings identical to training/finetune_claim_detector.py (lr 3e-6, 4 epochs, batch 8, seed 42,
class-weighted CE, max_len 256) but NO early stopping / checkpoint selection, so the held-out
paper is never used for model selection. Each fold is also scored on the 848-claim ground truth."""

import argparse, gc, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments
from training.finetune_claim_detector import (
    load_and_prepare,
    ClaimDataset,
    WeightedLossTrainer,
    LABEL_NAMES,
    OLD_TO_NEW_TAXONOMY,
)

ap = argparse.ArgumentParser()
ap.add_argument("--base_checkpoint", default="models/claim_detector")
ap.add_argument("--input", default="data/annotations/ground_truth_finetune.csv")
ap.add_argument("--gt", default="data/annotations/ground_truth.csv")
ap.add_argument("--out_dir", default="sensitivity_lopo")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
out = Path(a.out_dir)
out.mkdir(exist_ok=True, parents=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

tr0, va0 = load_and_prepare(
    a.input,
    a.seed,
    ["Atacama", "storyline", "OncoTraj"],
    0.95,
    ["Native language identification"],
    "paper",
)
df = pd.concat([tr0, va0], ignore_index=True)  # same cleaned 666 claims
gt = pd.read_csv(a.gt)
gt = gt[gt.is_claim == 1].dropna(subset=["text", "claim_type"]).copy()
gt["label"] = (
    gt.claim_type.str.strip()
    .map(OLD_TO_NEW_TAXONOMY)
    .map({n: i for i, n in enumerate(LABEL_NAMES)})
)
tok = AutoTokenizer.from_pretrained(a.base_checkpoint)


@torch.no_grad()
def predict(model, texts, max_len, bs=32):
    model.eval()
    out_ = []
    for i in range(0, len(texts), bs):
        enc = tok(
            list(texts[i : i + bs]),
            return_tensors="pt",
            truncation=True,
            max_length=max_len,
            padding=True,
        ).to(dev)
        out_ += model(**enc).logits.argmax(-1).tolist()
    return np.array(out_)


def load_base():
    return AutoModelForSequenceClassification.from_pretrained(a.base_checkpoint, num_labels=3).to(
        dev
    )


base = load_base()
gt_before = predict(base, gt.text.tolist(), 512)
rows, oof = [], []
before_ho = {}
for paper in sorted(df.paper_name.unique()):
    ho = df[df.paper_name == paper]
    before_ho[paper] = predict(base, ho.text.tolist(), 256)
del base
gc.collect()
torch.cuda.empty_cache()

for paper in sorted(df.paper_name.unique()):
    tr, ho = df[df.paper_name != paper], df[df.paper_name == paper]
    print(f"\n=== fold: held out '{paper[:50]}' (n={len(ho)}), train n={len(tr)} ===")
    model = load_base()
    w = torch.tensor(
        compute_class_weight("balanced", classes=np.arange(3), y=tr.label.values), dtype=torch.float
    )
    args = TrainingArguments(
        output_dir=str(out / "tmp"),
        num_train_epochs=4,
        per_device_train_batch_size=8,
        learning_rate=3e-6,
        warmup_ratio=0.1,
        weight_decay=0.01,
        seed=a.seed,
        save_strategy="no",
        eval_strategy="no",
        logging_steps=50,
        report_to="none",
    )
    WeightedLossTrainer(
        model=model,
        args=args,
        class_weights=w,
        train_dataset=ClaimDataset(tr.text, tr.label, tok, 256),
    ).train()
    p_ho = predict(model, ho.text.tolist(), 256)
    p_gt = predict(model, gt.text.tolist(), 512)
    rows.append(
        dict(
            held_out=paper,
            n_heldout=len(ho),
            heldout_acc_before=accuracy_score(ho.label, before_ho[paper]),
            heldout_acc_after=accuracy_score(ho.label, p_ho),
            heldout_f1_before=f1_score(ho.label, before_ho[paper], average="macro"),
            heldout_f1_after=f1_score(ho.label, p_ho, average="macro"),
            gt_acc=accuracy_score(gt.label, p_gt),
            gt_macro_f1=f1_score(gt.label, p_gt, average="macro"),
            gt_result_f1=f1_score(gt.label, p_gt, average=None, labels=[0, 1, 2])[2],
        )
    )
    print(rows[-1])
    oof.append(
        pd.DataFrame(
            dict(
                paper=paper,
                text=ho.text.values,
                true=ho.label_name.values,
                pred_before=[LABEL_NAMES[i] for i in before_ho[paper]],
                pred_after=[LABEL_NAMES[i] for i in p_ho],
            )
        )
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

res = pd.DataFrame(rows).round(4)
res.to_csv(out / "lopo_folds.csv", index=False)
o = pd.concat(oof)
o.to_csv(out / "lopo_oof_predictions.csv", index=False)
print("\n", res.to_string(index=False))
print(
    f"\nGround truth over 7 folds: acc {res.gt_acc.mean():.3f} +/- {res.gt_acc.std():.3f}, macro F1 {res.gt_macro_f1.mean():.3f} +/- {res.gt_macro_f1.std():.3f}, Result F1 {res.gt_result_f1.mean():.3f} +/- {res.gt_result_f1.std():.3f}"
)
for c in ["before", "after"]:
    print(
        f"Pooled out-of-fold ({len(o)} claims) {c}: acc {accuracy_score(o.true, o['pred_'+c]):.3f}, macro F1 {f1_score(o.true, o['pred_'+c], average='macro'):.3f}"
    )
