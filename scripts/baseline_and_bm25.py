"""Baselines and Retrieval Evaluation: TF-IDF/SVM classification and BM25 coverage.
Run from the repo root:
  python scripts/baseline_and_bm25.py <repo_root_path>

Needs:
  - data/annotations/scicite_train.csv
  - data/annotations/ground_truth_finetune.csv
  - data/annotations/ground_truth.csv
  - data/scifact/data/claims_dev.jsonl
  - data/scifact/data/corpus.jsonl

Notes: 
(1) Evaluates Logistic Regression (LR) and LinearSVC on TF-IDF features.
(2) Compares training on SciCite only, fine-tune set only, and combined.
(3) Computes BM25 and TF-IDF retrieval coverage (cited docs and gold evidence).
"""

import json, re, sys, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

R = sys.argv[1]
L = ["Method", "Background", "Result"]
M = {
    "Performance Comparison": "Result",
    "Statistical Claim": "Result",
    "Novelty Claim": "Method",
    "Methodology Claim": "Method",
    "Research Gap": "Background",
    "General Finding": "Background",
}
sc = pd.read_csv(f"{R}/data/annotations/scicite_train.csv")
sc["y"] = sc.label.map(dict(enumerate(L)))
ft = pd.read_csv(f"{R}/data/annotations/ground_truth_finetune.csv")
ft = ft[ft.is_claim == 1].drop_duplicates("text")
ft["y"] = ft.claim_type.map(M)
gt = pd.read_csv(f"{R}/data/annotations/ground_truth.csv")
gt = gt[gt.is_claim == 1].dropna(subset=["text", "claim_type"])
gt["y"] = gt.claim_type.str.strip().map(M)
print("scicite", len(sc), "finetune", len(ft), "gt", len(gt))


def ev(name, tr, clf):
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X = v.fit_transform(tr.text)
    clf.fit(X, tr.y)
    p = clf.predict(v.transform(gt.text))
    pr, rc, f, _ = precision_recall_fscore_support(gt.y, p, labels=L, zero_division=0)
    print(
        f"{name:34s} acc={accuracy_score(gt.y,p):.3f} macroF1={f1_score(gt.y,p,average='macro'):.3f} F1(M/B/R)={f.round(2).tolist()} recallR={rc[2]:.2f}"
    )


for nm, mk in [
    ("LR", lambda: LogisticRegression(max_iter=2000, class_weight="balanced")),
    ("LinearSVC", lambda: LinearSVC(class_weight="balanced")),
]:
    ev(f"{nm} | SciCite only", sc, mk())
    ev(f"{nm} | fine-tune set only", ft, mk())
    ev(f"{nm} | SciCite+fine-tune", pd.concat([sc, ft]), mk())
print("majority-class acc:", (gt.y == "Background").mean().round(3))
# retrieval coverage
from rank_bm25 import BM25Okapi

D = f"{R}/data/scifact/data"
cl = [json.loads(l) for l in open(f"{D}/claims_dev.jsonl")]
co = [json.loads(l) for l in open(f"{D}/corpus.jsonl")]
ids = [d["doc_id"] for d in co]
txt = [d["title"] + " " + " ".join(d["abstract"]) for d in co]
tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
bm = BM25Okapi([tok(t) for t in txt])
tv = TfidfVectorizer(ngram_range=(1, 2))
Xm = tv.fit_transform(txt)
withev = [c for c in cl if c["evidence"]]


def cov(fn, k, cs, key):
    return np.mean(
        [
            bool(
                set(fn(c["claim"], k))
                & {int(d) for d in (c[key] if key == "cited_doc_ids" else c[key])}
            )
            for c in cs
        ]
    )


def tf(q, k):
    s = (Xm @ tv.transform([q]).T).toarray().ravel()
    return [ids[i] for i in np.argsort(-s)[:k]]


def bmf(q, k):
    s = bm.get_scores(tok(q))
    return [ids[i] for i in np.argsort(-s)[:k]]


print("\nretrieval coverage (dev, n=300; cited docs) / gold-evidence coverage (n=%d)" % len(withev))
for k in [1, 3, 5, 10]:
    print(
        f"k={k:2d} TFIDF {cov(tf,k,cl,'cited_doc_ids'):.3f}/{cov(tf,k,withev,'evidence'):.3f}   BM25 {cov(bmf,k,cl,'cited_doc_ids'):.3f}/{cov(bmf,k,withev,'evidence'):.3f}"
    )
