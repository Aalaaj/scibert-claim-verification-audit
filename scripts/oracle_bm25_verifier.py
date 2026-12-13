"""Oracle / BM25 / TF-IDF retrieval + verifier on SciFact dev (n=300).
Run from the repo root:
  python scripts/oracle_bm25_verifier.py --model_path models/verifier
  (add --dry_run to check plumbing without the model)
Outputs sensitivity_retrieval/retrieval_comparison.csv + one predictions file per setting
(official SciFact format, for scifact-evaluator)."""

import argparse, json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep_retrieval_topk import (
    load_jsonl,
    build_retriever,
    retrieve_docs,
    select_sentences,
    Verifier,
    label_only_prf,
)
from rank_bm25 import BM25Okapi

ap = argparse.ArgumentParser()
ap.add_argument("--scifact_dir", default="data/scifact/data")
ap.add_argument("--model_path", default="models/verifier")
ap.add_argument("--out_dir", default="sensitivity_retrieval")
ap.add_argument("--k_sents", type=int, default=2)
ap.add_argument("--dry_run", action="store_true")
a = ap.parse_args()
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
claims = load_jsonl(os.path.join(a.scifact_dir, "claims_dev.jsonl"))
corpus = load_jsonl(os.path.join(a.scifact_dir, "corpus.jsonl"))
by_id = {d["doc_id"]: d for d in corpus}
ids = [d["doc_id"] for d in corpus]
vec, mat = build_retriever(corpus)
tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
bm = BM25Okapi([tok(d["title"] + " " + " ".join(d["abstract"])) for d in corpus])
ver = Verifier(a.model_path, dry_run=a.dry_run)


def r_tfidf(c, k):
    return retrieve_docs(c["claim"], vec, mat, ids, k)


def r_bm25(c, k):
    return [ids[i] for i in np.argsort(-bm.get_scores(tok(c["claim"])))[:k]]


def r_oracle(c, k):
    return [int(d) for d in c["evidence"]]  # gold evidence documents


def run(retr, k):
    preds = []
    for c in claims:
        ev = {}
        for did in retr(c, k):
            sents = by_id[did]["abstract"]
            sel = select_sentences(c["claim"], sents, a.k_sents)
            if not sel:
                continue
            lab = ver.predict(c["claim"], " ".join(sents[i] for i in sel))
            if lab != "NEI":
                ev[str(did)] = {"sentences": sel, "label": lab}
        preds.append({"id": c["id"], "evidence": ev})
    return preds


rows = []
for name, retr, k in [
    ("tfidf", r_tfidf, 1),
    ("tfidf", r_tfidf, 3),
    ("bm25", r_bm25, 1),
    ("bm25", r_bm25, 3),
    ("bm25", r_bm25, 5),
    ("oracle", r_oracle, 0),
]:
    preds = run(retr, k)
    p, r, f1 = label_only_prf(claims, preds)
    rows.append(
        dict(
            retriever=name,
            k_docs=k or "gold",
            precision=round(p, 3),
            recall=round(r, 3),
            f1=round(f1, 3),
        )
    )
    with open(out / f"predictions_{name}_k{k}.jsonl", "w") as f:
        for x in preds:
            f.write(json.dumps(x) + "\n")
    print(rows[-1])
df = pd.DataFrame(rows)
df.to_csv(out / "retrieval_comparison.csv", index=False)
print(df.to_string(index=False))
