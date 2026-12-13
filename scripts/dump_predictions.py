"""Dump per-example predictions for error analysis. Run from the repo root:
  python scripts/dump_predictions.py --typing_model models/claim_detector_finetuned --verifier_model models/verifier
Writes error_analysis/typing_predictions.csv and error_analysis/verifier_predictions.csv (send me these two).
"""

import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--typing_model", default="models/claim_detector_finetuned")
ap.add_argument("--verifier_model", default="models/verifier")
ap.add_argument("--gt", default="data/annotations/ground_truth.csv")
ap.add_argument("--pairs", default="data/annotations/verifier_pairs_dev.csv")
a = ap.parse_args()
out = Path("error_analysis")
out.mkdir(exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
T3 = ["Method", "Background", "Result"]
V3 = ["SUPPORT", "CONTRADICT", "NEI"]
M = {
    "Performance Comparison": "Result",
    "Statistical Claim": "Result",
    "Novelty Claim": "Method",
    "Methodology Claim": "Method",
    "Research Gap": "Background",
    "General Finding": "Background",
}


@torch.no_grad()
def run(path, first, second, max_len, bs=32):
    tk = AutoTokenizer.from_pretrained(path)
    m = AutoModelForSequenceClassification.from_pretrained(path).to(dev).eval()
    pr, pm = [], []
    for i in range(0, len(first), bs):
        enc = tk(
            first[i : i + bs],
            second[i : i + bs] if second else None,
            return_tensors="pt",
            truncation=True,
            max_length=max_len,
            padding=True,
        ).to(dev)
        p = m(**enc).logits.softmax(-1)
        pr += p.argmax(-1).tolist()
        pm += p.max(-1).values.tolist()
    return pr, pm


g = pd.read_csv(a.gt)
g = g[g.is_claim == 1].dropna(subset=["text", "claim_type"]).copy()
g["true"] = g.claim_type.str.strip().map(M)
pr, pm = run(a.typing_model, g.text.astype(str).tolist(), None, 512)
g["pred"] = [T3[i] for i in pr]
g["prob"] = pm
g[["paper_name", "text", "claim_type", "true", "pred", "prob"]].to_csv(
    out / "typing_predictions.csv", index=False
)
print("typing acc", (g.true == g.pred).mean().round(3))

v = pd.read_csv(a.pairs)
pr, pm = run(a.verifier_model, v.claim.astype(str).tolist(), v.evidence.astype(str).tolist(), 256)
v["pred"] = [V3[i] for i in pr]
v["prob"] = pm
v.to_csv(out / "verifier_predictions.csv", index=False)
print("verifier acc", (v.label == v.pred).mean().round(3))
print(pd.crosstab(v.label, v.pred))
