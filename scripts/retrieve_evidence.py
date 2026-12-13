"""
Abstract retrieval for the full retrieve-verify pipeline (Section: Option 3
build -- retrieval + rationale + verification, for a valid SciFact
leaderboard-style comparison).

Matches VeriSci's own original TF-IDF retrieval baseline exactly (see
allenai/scifact doc/model.md): unigrams+bigrams, top-k=3 documents per
claim, cosine similarity over a corpus-wide TF-IDF matrix. Using the same
parameters as the original baseline means any downstream comparison is
apples-to-apples on the retrieval step specifically.

Each corpus document is represented as: title + " " + joined abstract
sentences. Each claim is represented as its raw claim text -- no query
expansion, matching the baseline's simplicity.

Usage
-----
    python scripts/retrieve_evidence.py --split dev
    python scripts/retrieve_evidence.py --split test --k 3

Produces:
    data/annotations/abstract_retrieval_{split}.jsonl
    -- one line per claim: {"claim_id": int, "doc_ids": [int, ...]}
    matching the field names VeriSci's own pipeline scripts use, so this
    output can be fed directly into a rationale-selection or verification
    step, or into scifact-evaluator-compatible prediction formatting.
"""

import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def doc_to_text(doc):
    abstract = doc.get("abstract", [])
    if isinstance(abstract, str):
        abstract = [abstract]
    return (doc.get("title", "") + " " + " ".join(abstract)).strip()


def main(corpus_path, claims_path, output_path, k, min_gram, max_gram):
    print(f"Loading corpus from {corpus_path}...")
    corpus = load_jsonl(corpus_path)
    doc_ids = [doc["doc_id"] for doc in corpus]
    doc_texts = [doc_to_text(doc) for doc in corpus]
    print(f"  {len(corpus)} documents loaded.")

    print(f"Loading claims from {claims_path}...")
    claims = load_jsonl(claims_path)
    print(f"  {len(claims)} claims loaded.")

    print(f"Fitting TF-IDF vectorizer (ngram_range=({min_gram},{max_gram}))...")
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(min_gram, max_gram),
    )
    # Fit on corpus + claims together so claim vocabulary that doesn't
    # appear in the corpus is still represented (matches VeriSci's own
    # approach of a shared vocabulary for query/document similarity).
    all_texts = doc_texts + [c["claim"] for c in claims]
    vectorizer.fit(all_texts)

    doc_matrix = vectorizer.transform(doc_texts)
    claim_matrix = vectorizer.transform([c["claim"] for c in claims])

    print(
        f"Scoring {len(claims)} claims against {len(corpus)} documents " f"(top-{k} retrieval)..."
    )
    sims = cosine_similarity(claim_matrix, doc_matrix)

    results = []
    for i, claim in enumerate(claims):
        top_k_idx = sims[i].argsort()[::-1][:k]
        retrieved_doc_ids = [int(doc_ids[j]) for j in top_k_idx]
        results.append({"claim_id": claim["id"], "doc_ids": retrieved_doc_ids})

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(f"✅ Saved {len(results)} retrieval results to {output_path}")

    # Quick sanity check against gold cited_doc_ids, where available --
    # not a substitute for the real evaluator, just a fast local signal.
    has_gold = any("cited_doc_ids" in c for c in claims)
    if has_gold:
        hits = 0
        checkable = 0
        for claim, r in zip(claims, results):
            gold = set(str(d) for d in claim.get("cited_doc_ids", []))
            if not gold:
                continue
            checkable += 1
            retrieved = set(str(d) for d in r["doc_ids"])
            if gold & retrieved:
                hits += 1
        if checkable:
            print(
                f"Quick check: at least one gold cited doc retrieved for "
                f"{hits}/{checkable} claims with cited docs ({hits/checkable:.1%}). "
                f"This is a rough sanity signal, not the official metric."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=str, default="data/scifact/data/corpus.jsonl")
    parser.add_argument("--split", type=str, choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--output_dir", type=str, default="data/annotations")
    parser.add_argument(
        "--k", type=int, default=3, help="Top-k documents to retrieve (VeriSci default: 3)"
    )
    parser.add_argument("--min_gram", type=int, default=1)
    parser.add_argument("--max_gram", type=int, default=2)
    args = parser.parse_args()

    claims_path = f"data/scifact/data/claims_{args.split}.jsonl"
    output_path = f"{args.output_dir}/abstract_retrieval_{args.split}.jsonl"

    main(args.corpus, claims_path, output_path, args.k, args.min_gram, args.max_gram)
