"""Intra-annotator reliability: agreement between an original and a re-annotation round.
Run from the repo root:
  python scripts/compute_intra_annotator_kappa.py
Needs data/annotations/intra_annotator_comparison_FULL.csv and, optionally,
error_analysis/typing_predictions.csv (from scripts/dump_predictions.py) for the model comparison.

Notes: (1) the label 'Methodology' (a spelling variant that appears 4 times in the second round) is
normalised to 'Methodology Claim'; (2) kappa is reported separately for the six original categories and
for the three-class Method/Background/Result scheme; (3) bootstrap 95% CIs (5,000 resamples)."""

import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import cohen_kappa_score as ck, accuracy_score, confusion_matrix

SRC = "data/annotations/intra_annotator_comparison_FULL.csv"
PRED = "error_analysis/typing_predictions.csv"
M = {
    "Performance Comparison": "Result",
    "Statistical Claim": "Result",
    "Novelty Claim": "Method",
    "Methodology Claim": "Method",
    "Research Gap": "Background",
    "General Finding": "Background",
}
L3 = ["Method", "Background", "Result"]
f = pd.read_csv(SRC).rename(columns={"is_claim": "new_claim", "claim_type": "new_type"})
a = f.is_claim_ORIGINAL.astype(int)
b = f.new_claim.astype(int)
rng = np.random.default_rng(0)


def ci(x, y, n=5000):
    x, y = np.asarray(x), np.asarray(y)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        try:
            v.append(ck(x[i], y[i]))
        except Exception:
            pass
    return np.percentile(v, [2.5, 97.5])


def report(name, x, y):
    k = ck(x, y)
    lo, hi = ci(x, y)
    ag = (np.asarray(x) == np.asarray(y)).sum()
    print(
        f"{name:34s} n={len(x):3d} agreement {ag}/{len(x)} ({ag/len(x):.1%})  kappa {k:.3f}  95% CI [{lo:.3f}, {hi:.3f}]"
    )


print("== Intra-annotator agreement (original vs re-annotation) ==")
report("claim vs non-claim", a, b)
both = f[(a == 1) & (b == 1)].copy()
both["o6"] = (
    both.claim_type_ORIGINAL.astype(str).str.strip().replace({"Methodology": "Methodology Claim"})
)
both["n6"] = both.new_type.astype(str).str.strip().replace({"Methodology": "Methodology Claim"})
both["o3"] = both.o6.map(M)
both["n3"] = both.n6.map(M)
assert both.o3.notna().all() and both.n3.notna().all(), "unmapped label"
report("claim type, six categories", both.o6, both.n6)
report("claim type, three classes", both.o3, both.n3)
print("\nThree-class confusion (rows = original, columns = re-annotation):")
print(pd.DataFrame(confusion_matrix(both.o3, both.n3, labels=L3), index=L3, columns=L3))
d = both[both.o3 != both.n3]
print("\nThree-class disagreements:", len(d))
print(pd.crosstab(d.o3, d.n3))
print(
    "Method<->Background share of three-class disagreements: %d/%d"
    % (
        ((d.o3.isin(["Method", "Background"])) & (d.n3.isin(["Method", "Background"]))).sum(),
        len(d),
    )
)
if Path(PRED).exists():
    t = pd.read_csv(PRED)
    m = both.merge(t[["text", "pred"]], on="text", how="left").dropna(subset=["pred"])
    print(f"\n== Model vs annotators (n={len(m)} claims in both rounds) ==")
    for nm, col in [("original", "o3"), ("re-annotation", "n3")]:
        print(
            f"model vs {nm:14s} accuracy {accuracy_score(m[col],m.pred):.3f}  kappa {ck(m[col],m.pred):.3f}"
        )
    ag = m[m.o3 == m.n3]
    print(
        f"model accuracy where both rounds agree: {accuracy_score(ag.o3,ag.pred):.3f} (n={len(ag)})"
    )
else:
    print("\n(typing predictions not found; skipping model comparison)")
both.to_csv("data/annotations/intra_annotator_typing_pairs.csv", index=False)
