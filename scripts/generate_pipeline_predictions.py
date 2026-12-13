"""
Official prediction schema (allenai/scifact doc/evaluation.md):
    {
      "id": <int claim id>,
      "evidence": {
        "<doc_id>": {"label": "SUPPORT"|"CONTRADICT", "sentences": [int, ...]}
      }
    }
Note: only SUPPORT/CONTRADICT are valid `label` values. A document
classified NEI is simply omitted from `evidence` -- it is not written
with a "NEI" label, since that enum value doesn't exist in the official
schema. `evidence` may be an empty dict if every retrieved document was
classified NEI.

Usage
-----
    python scripts/retrieve_evidence.py --split dev               # step 1 (prior script)
    python scripts/generate_pipeline_predictions.py --split dev   # this script

Produces:
    data/annotations/pipeline_predictions_{split}.jsonl

To score against the real evaluator (requires cloning
allenai/scifact-evaluator separately):
    python evaluator/eval.py \\
        --labels_file data/scifact/data/claims_{split}.jsonl \\
        --preds_file data/annotations/pipeline_predictions_{split}.jsonl \\
        --verbose
"""

import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.models.verifier import EntailmentSupportChecker


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_rationale_sentences(claim_text, abstract_sentences, k=2, min_gram=1, max_gram=1):
    if not abstract_sentences:
        return []
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(min_gram, max_gram))
    try:
        matrix = vectorizer.fit_transform([claim_text] + abstract_sentences)
    except ValueError:
        # e.g. all sentences are stopwords-only after removal; fall back to first sentence
        return [0] if abstract_sentences else []
    claim_vec = matrix[0:1]
    sentence_vecs = matrix[1:]
    sims = cosine_similarity(claim_vec, sentence_vecs)[0]
    top_k_idx = sims.argsort()[::-1][:k]
    return sorted(int(i) for i in top_k_idx)


def main(corpus_path, claims_path, retrieval_path, output_path, k_sentences):
    print(f"Loading corpus from {corpus_path}...")
    corpus = load_jsonl(corpus_path)
    corpus_by_id = {}
    for doc in corpus:
        abstract = doc.get("abstract", [])
        if isinstance(abstract, str):
            abstract = [abstract]
        corpus_by_id[str(doc["doc_id"])] = abstract

    print(f"Loading claims from {claims_path}...")
    claims = load_jsonl(claims_path)
    claims_by_id = {c["id"]: c for c in claims}

    print(f"Loading retrieval results from {retrieval_path}...")
    retrieval = load_jsonl(retrieval_path)

    print("Loading EntailmentSupportChecker...")
    checker = EntailmentSupportChecker()
    if not checker.is_available:
        raise SystemExit(
            "EntailmentSupportChecker model not found/loaded -- train it first "
            "(training/train_verifier.py) before running the full pipeline."
        )

    predictions = []
    for i, r in enumerate(retrieval):
        claim = claims_by_id.get(r["claim_id"])
        if claim is None:
            continue
        claim_text = claim["claim"]
        evidence = {}

        for doc_id in r["doc_ids"]:
            abstract_sentences = corpus_by_id.get(str(doc_id))
            if not abstract_sentences:
                continue

            rationale_idx = select_rationale_sentences(
                claim_text, abstract_sentences, k=k_sentences
            )
            rationale_text = " ".join(abstract_sentences[j] for j in rationale_idx)
            if not rationale_text.strip():
                continue

            label, confidence = checker.classify(claim_text, rationale_text)

            # Official schema: only SUPPORT/CONTRADICT are valid labels.
            # NEI documents are omitted from `evidence` entirely.
            if label in ("SUPPORT", "CONTRADICT"):
                evidence[str(doc_id)] = {"label": label, "sentences": rationale_idx}

        predictions.append({"id": r["claim_id"], "evidence": evidence})

        if (i + 1) % 25 == 0 or (i + 1) == len(retrieval):
            print(f"  processed {i + 1}/{len(retrieval)} claims...")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p) + "\n")

    n_with_evidence = sum(1 for p in predictions if p["evidence"])
    print(f"✅ Saved {len(predictions)} predictions to {output_path}")
    print(
        f"   {n_with_evidence}/{len(predictions)} claims have at least one "
        f"non-NEI predicted document ({n_with_evidence / len(predictions):.1%})."
    )
    print(
        "\nTo score with the official evaluator, clone allenai/scifact-evaluator "
        "and run evaluator/eval.py with --labels_file pointing at the matching "
        "claims_{split}.jsonl and --preds_file pointing at this output."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=str, default="data/scifact/data/corpus.jsonl")
    parser.add_argument("--split", type=str, choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--retrieval_dir", type=str, default="data/annotations")
    parser.add_argument("--output_dir", type=str, default="data/annotations")
    parser.add_argument(
        "--k_sentences",
        type=int,
        default=2,
        help="Rationale sentences per document (VeriSci TF-IDF baseline default: 2)",
    )
    args = parser.parse_args()

    claims_path = f"data/scifact/data/claims_{args.split}.jsonl"
    retrieval_path = f"{args.retrieval_dir}/abstract_retrieval_{args.split}.jsonl"
    output_path = f"{args.output_dir}/pipeline_predictions_{args.split}.jsonl"

    main(args.corpus, claims_path, retrieval_path, output_path, args.k_sentences)
