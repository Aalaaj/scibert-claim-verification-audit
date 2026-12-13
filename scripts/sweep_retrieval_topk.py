"""
Sensitivity sweep: retrieval depth (top-k documents, top-k sentences) of the
TF-IDF retrieve-then-verify pipeline on SciFact dev (n=300).

What it does (per configuration)
--------------------------------
  1. TF-IDF abstract retrieval (unigrams+bigrams) -> top-k_docs documents.
  2. TF-IDF rationale selection inside each retrieved document
     (unigrams only) -> top-k_sents sentences.
  3. Classify each (claim, selected-sentences) pair with the fine-tuned
     verifier (SUPPORT / CONTRADICT / NEI); NEI documents are dropped,
     exactly as in the main pipeline (Section 3.5 of the paper).
  4. Report:
       - retrieval coverage: fraction of claims for which at least one cited
         document is in the top-k_docs (comparable to the "62.0% at k=3"
         figure in the paper), plus gold_evidence_coverage (same, restricted to
         claims with gold evidence, using the gold evidence documents);
       - abstract label-only precision / recall / F1 (re-implemented here;
         k_docs=3,k_sents=2 should reproduce ~0.199 F1 -- see the check
         printed at the end);
       - a predictions file per configuration in the OFFICIAL SciFact
         schema, so the unmodified official evaluator can score every
         metric (sentence selection, sentence+label, ...) -- the exact
         command is printed. Use the official numbers in the paper; the
         built-in label-only metric is a quick cross-check.

Usage
-----
    # real run (needs the trained verifier at models/verifier, ideally a GPU)
    python sweep_retrieval_topk.py \
        --scifact_dir data/scifact/data \
        --model_path models/verifier

    # plumbing/coverage check only, no model needed (labels everything SUPPORT)
    python sweep_retrieval_topk.py --scifact_dir data/scifact/data --dry_run

Outputs (in --out_dir, default sensitivity_topk/)
-------------------------------------------------
    topk_sweep_results.csv
    predictions_docs{K}_sents{S}.jsonl     (official evaluator format)
    fig_topk_sweep.png
"""

import argparse
import itertools
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

LABELS = ["SUPPORT", "CONTRADICT", "NEI"]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_retriever(corpus, stop_words=None, sublinear_tf=False):
    # Defaults = plain scikit-learn TfidfVectorizer(ngram_range=(1, 2)), which
    # (on title+abstract) gives ~0.63 cited-document coverage at k=3 on SciFact dev,
    # close to the 62.0% in the paper. If your main pipeline used other
    # vectorizer settings, pass --stop_words / --sublinear_tf to match them.
    texts = [d["title"] + " " + " ".join(d["abstract"]) for d in corpus]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words=stop_words, sublinear_tf=sublinear_tf)
    mat = vec.fit_transform(texts)
    return vec, mat


def retrieve_docs(claim, vec, mat, doc_ids, k):
    q = vec.transform([claim])
    sims = (mat @ q.T).toarray().ravel()  # rows are L2-normalised -> cosine
    top = np.argsort(-sims)[:k]
    return [doc_ids[i] for i in top]


def select_sentences(claim, sents, k):
    if not sents:
        return []
    vec = TfidfVectorizer(ngram_range=(1, 1))
    try:
        m = vec.fit_transform(sents + [claim])
    except ValueError:  # empty vocabulary
        return list(range(min(k, len(sents))))
    sims = (m[:-1] @ m[-1].T).toarray().ravel()
    top = np.argsort(-sims)[:k]
    return sorted(int(i) for i in top)


class Verifier:
    def __init__(self, model_path, max_length=256, dry_run=False):
        self.dry_run = dry_run
        self.cache = {}
        if dry_run:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(self.device)
        self.model.eval()
        self.max_length = max_length

    def predict(self, claim, evidence):
        if self.dry_run:
            return "SUPPORT"
        key = (claim, evidence)
        if key not in self.cache:
            enc = self.tok(
                claim,
                evidence,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
            ).to(self.device)
            with self.torch.no_grad():
                idx = int(self.model(**enc).logits.argmax(-1).item())
            self.cache[key] = LABELS[idx]
        return self.cache[key]


def run_config(claims, corpus_by_id, vec, mat, doc_ids, verifier, k_docs, k_sents):
    preds = []
    for c in claims:
        evidence = {}
        for did in retrieve_docs(c["claim"], vec, mat, doc_ids, k_docs):
            sents = corpus_by_id[did]["abstract"]
            sel = select_sentences(c["claim"], sents, k_sents)
            if not sel:
                continue
            label = verifier.predict(c["claim"], " ".join(sents[i] for i in sel))
            if label == "NEI":  # NEI is not a valid predicted label in the official schema
                continue
            evidence[str(did)] = {"sentences": sel, "label": label}
        preds.append({"id": c["id"], "evidence": evidence})
    return preds


def label_only_prf(claims, preds):
    """Abstract label-only P/R/F1 (SciFact definition)."""
    by_id = {p["id"]: p["evidence"] for p in preds}
    # Coverage must count retrieved docs INCLUDING those dropped as NEI, so it is
    # computed separately in main(); this function only returns P/R/F1.
    n_pred = n_gold = n_correct = 0
    for c in claims:
        gold = {}
        for did, ev_sets in c["evidence"].items():
            gold[str(did)] = ev_sets[0]["label"]  # all sets of one doc share a label
        pred = by_id[c["id"]]
        n_gold += len(gold)
        n_pred += len(pred)
        n_correct += sum(1 for d, v in pred.items() if gold.get(d) == v["label"])
    p = n_correct / n_pred if n_pred else 0.0
    r = n_correct / n_gold if n_gold else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scifact_dir", default="data/scifact/data")
    ap.add_argument("--model_path", default="models/verifier")
    ap.add_argument("--split", default="claims_dev.jsonl")
    ap.add_argument("--k_docs", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--k_sents", type=int, nargs="+", default=[2])
    ap.add_argument("--out_dir", default="sensitivity_topk")
    ap.add_argument(
        "--stop_words",
        default=None,
        choices=[None, "english"],
        help="match your main pipeline's retriever settings",
    )
    ap.add_argument("--sublinear_tf", action="store_true")
    ap.add_argument(
        "--dry_run",
        action="store_true",
        help="skip the verifier (labels everything SUPPORT); checks retrieval/coverage only",
    )
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    claims = load_jsonl(os.path.join(args.scifact_dir, args.split))
    corpus = load_jsonl(os.path.join(args.scifact_dir, "corpus.jsonl"))
    corpus_by_id = {d["doc_id"]: d for d in corpus}
    doc_ids = [d["doc_id"] for d in corpus]
    vec, mat = build_retriever(corpus, args.stop_words, args.sublinear_tf)
    verifier = Verifier(args.model_path, dry_run=args.dry_run)
    with_ev = [c for c in claims if c["evidence"]]
    print(f"{len(claims)} claims ({len(with_ev)} with gold evidence), {len(corpus)} documents")

    rows = []
    for k_docs, k_sents in itertools.product(args.k_docs, args.k_sents):
        # coverage uses the raw retrieval, independent of the verifier
        retrieved = {
            c["id"]: set(retrieve_docs(c["claim"], vec, mat, doc_ids, k_docs)) for c in claims
        }
        # coverage = share of ALL claims with >=1 cited document in the top-k
        # (the paper's "62.0% at k=3"); gold_cov = same but only claims with gold evidence,
        # counting gold evidence documents.
        cov = np.mean(
            [
                bool(retrieved[c["id"]] & {int(d) for d in c.get("cited_doc_ids", [])})
                for c in claims
            ]
        )
        gold_cov = np.mean(
            [bool(retrieved[c["id"]] & {int(d) for d in c["evidence"]}) for c in with_ev]
        )
        preds = run_config(claims, corpus_by_id, vec, mat, doc_ids, verifier, k_docs, k_sents)
        p, r, f1 = label_only_prf(claims, preds)
        rows.append(
            dict(
                k_docs=k_docs,
                k_sents=k_sents,
                retrieval_coverage=round(cov, 3),
                gold_evidence_coverage=round(gold_cov, 3),
                label_only_precision=round(p, 3),
                label_only_recall=round(r, 3),
                label_only_f1=round(f1, 3),
            )
        )
        pf = out / f"predictions_docs{k_docs}_sents{k_sents}.jsonl"
        with open(pf, "w", encoding="utf-8") as f:
            for pr in preds:
                f.write(json.dumps(pr) + "\n")
        print(
            f"k_docs={k_docs:<3} k_sents={k_sents}  coverage={cov:.3f}  "
            f"P={p:.3f} R={r:.3f} F1={f1:.3f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(out / "topk_sweep_results.csv", index=False)
    print("\n", df.to_string(index=False))

    # sanity check against the paper's main configuration
    main_cfg = df[(df.k_docs == 3) & (df.k_sents == 2)]  # needs k_docs 3 and k_sents 2 in the sweep
    if len(main_cfg) and not args.dry_run:
        print(
            f"\nCheck: paper reports 0.199 abstract label-only F1 and 62.0% coverage at "
            f"k_docs=3,k_sents=2; this run gives F1={main_cfg.label_only_f1.iloc[0]}, "
            f"coverage={main_cfg.retrieval_coverage.iloc[0]}. Small differences are "
            f"possible; report official-evaluator numbers."
        )

    # figure
    try:
        import matplotlib.pyplot as plt

        d = df[df.k_sents == df.k_sents.iloc[0]]
        fig, ax = plt.subplots(figsize=(6.5, 4.3))
        ax.plot(
            d.k_docs, d.retrieval_coverage, marker="o", color="#4C72B0", label="Retrieval coverage"
        )
        if not args.dry_run:
            ax.plot(
                d.k_docs,
                d.label_only_f1,
                marker="s",
                color="#55A868",
                label="Abstract label-only F1",
            )
            ax.plot(
                d.k_docs,
                d.label_only_precision,
                marker="^",
                color="#DD8452",
                label="Abstract label-only precision",
            )
        ax.set_xlabel("Retrieved documents per claim (k)")
        ax.set_ylabel("Score")
        ax.set_xticks(list(d.k_docs))
        ax.set_ylim(0, 1.0)
        ax.set_title("Sensitivity to Retrieval Depth\n(SciFact dev, n=300)")
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(out / "fig_topk_sweep.png", dpi=150, bbox_inches="tight")
        print(f"Saved {out/'fig_topk_sweep.png'}")
    except Exception as e:  # plotting must never lose the numeric results
        print("Figure skipped:", e)

    print("\nOfficial evaluator (run once per predictions file, unmodified scifact-evaluator):")
    print(
        "  python <scifact-evaluator>/evaluate.py --labels_file "
        f"{os.path.join(args.scifact_dir, args.split)} --corpus_file "
        f"{os.path.join(args.scifact_dir, 'corpus.jsonl')} --preds_file "
        f"{out}/predictions_docs3_sents2.jsonl"
    )
    print("  (use the same command / flags you used for the main Section 5.3 numbers)")


if __name__ == "__main__":
    main()
