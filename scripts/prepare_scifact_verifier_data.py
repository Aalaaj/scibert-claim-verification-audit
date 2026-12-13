"""
Build real (claim, evidence, label) training pairs from SciFact for the
Paper entailment verifier (EntailmentSupportChecker).

Why this script exists
-----------------------
The previous `prepare_verifier_data()` in training/dataset.py trained on
`{"text": claim, "label": label}` -- i.e. the claim text ALONE. That's not
a solvable task: whether a claim is SUPPORTED, CONTRADICTED, or has
NOT-ENOUGH-INFO depends on what evidence exists, not on the claim's
wording by itself. A verifier model needs (claim, evidence) PAIRS as
input, with the evidence sentence(s) actually included.

This script builds those pairs directly from SciFact's real schema:
  - claims_train.jsonl / claims_dev.jsonl: each claim has an `evidence`
    dict keyed by cited document ID, each entry giving which sentences
    of that document's abstract support/contradict the claim.
  - corpus.jsonl: each document's abstract, as a list of sentences.

For each claim:
  1. For every cited document WITH an evidence entry -> one pair per
     evidence group, using exactly the annotated sentence(s), labeled
     SUPPORT or CONTRADICT (as SciFact already labels it).
  2. For every cited document WITHOUT an evidence entry -> one NEI pair,
     using that document's abstract (cited, but doesn't actually address
     the claim -- this is "unsubstantiated relative to this source").
  3. A configurable number of NEI pairs against RANDOM, unrelated
     documents -- this matters because at real inference time (via
     Semantic Scholar retrieval in verifier.py), most retrieved
     "candidate" papers will simply be irrelevant, not "cited but
     inconclusive". Without these hard negatives the model would never
     see a true not-related-at-all example during training.

Usage
-----
    # Option 1: Use downloaded data directly (recommended)
    python scripts/prepare_scifact_verifier_data.py --scifact_data_dir data/scifact
    
    # Option 2: Let it try to clone (may fail)
    python scripts/prepare_scifact_verifier_data.py
    
    # Option 3: With custom output directory
    python scripts/prepare_scifact_verifier_data.py \
        --scifact_data_dir data/scifact \
        --output_dir data/annotations \
        --negatives_per_claim 2

Produces:
    data/annotations/verifier_pairs_train.csv
    data/annotations/verifier_pairs_dev.csv
    each with columns: claim, evidence, label
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

SCIFACT_REPO_URL = "https://github.com/allenai/scifact.git"

# Default data directory (change this to where you downloaded the data)
DEFAULT_DATA_DIR = "data/scifact"


def find_data_directory(search_path: Path) -> Path:
    """Find the directory containing corpus.jsonl by searching recursively."""
    print(f"🔍 Searching for data in {search_path}...")

    # First check if the path itself contains corpus.jsonl
    if (search_path / "corpus.jsonl").exists():
        return search_path

    # Check common subdirectories
    common_dirs = ["data", "scifact/data", "scifact-main/data", "scifact-main"]
    for subdir in common_dirs:
        test_path = search_path / subdir
        if test_path.exists() and (test_path / "corpus.jsonl").exists():
            return test_path

    # Recursive search
    for root, dirs, files in os.walk(search_path):
        if "corpus.jsonl" in files:
            return Path(root)

    return search_path  # Return original if not found


def clone_scifact(cache_dir: str) -> Path:
    """Clone (or reuse a cached clone of) the official SciFact repo."""
    repo_path = Path(cache_dir) / "scifact_repo"
    data_path = repo_path / "data"

    if data_path.exists() and (data_path / "corpus.jsonl").exists():
        print(f"✅ Using cached SciFact clone at {repo_path}")
        return data_path

    print(f"⬇️  Cloning {SCIFACT_REPO_URL} into {repo_path} ...")
    os.makedirs(cache_dir, exist_ok=True)

    # Handle Windows permission issues
    if repo_path.exists():
        print("   Removing existing repo (may take a moment)...")
        try:
            # Try with retries for Windows
            import time

            for attempt in range(3):
                try:
                    shutil.rmtree(repo_path)
                    break
                except PermissionError:
                    print(f"   Attempt {attempt+1}/3: Permission denied, retrying...")
                    time.sleep(1)
        except Exception as e:
            print(f"   ⚠️ Could not remove: {e}")
            # Try renaming instead
            backup_path = repo_path.parent / f"scifact_repo_backup_{random.randint(1, 10000)}"
            try:
                os.rename(repo_path, backup_path)
                print(f"   Renamed to {backup_path}")
            except Exception as e2:
                print(f"   ❌ Please manually delete {repo_path}")

    result = subprocess.run(
        ["git", "clone", "--depth", "1", SCIFACT_REPO_URL, str(repo_path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git clone failed: {result.stderr}\n"
            f"Please download the data manually and use --scifact_data_dir"
        )

    # Check different possible locations
    data_path = find_data_directory(repo_path)
    if not (data_path / "corpus.jsonl").exists():
        # Try to find it in common locations
        possible_paths = [
            repo_path / "data",
            repo_path / "scifact/data",
            repo_path / "src/data",
        ]
        for path in possible_paths:
            if path.exists() and (path / "corpus.jsonl").exists():
                data_path = path
                break

    if not (data_path / "corpus.jsonl").exists():
        print(f"⚠️  Could not find data files in the cloned repo.")
        print(f"   Please use --scifact_data_dir with your downloaded data.")
        print(f"   Example: --scifact_data_dir data/scifact")
        raise FileNotFoundError("corpus.jsonl not found in cloned repository")

    print("✅ Clone complete.")
    return data_path


def load_jsonl(path: Path) -> List[Dict]:
    """Load JSONL file with error handling."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"⚠️  Warning: Could not parse line {line_num}: {e}")
                continue
    return data


def build_pairs(
    claims: List[Dict], corpus_by_id: Dict[str, Dict], negatives_per_claim: int, seed: int
) -> List[Dict]:
    """Turn SciFact claims + corpus into (claim, evidence, label) rows."""
    rng = random.Random(seed)
    all_doc_ids = list(corpus_by_id.keys())
    pairs = []

    for claim_obj in claims:
        claim_text = claim_obj.get("claim", "").strip()
        if not claim_text:
            continue

        evidence_dict = claim_obj.get("evidence", {}) or {}

        # Handle both string and int doc IDs
        cited_doc_ids = [str(d) for d in claim_obj.get("cited_doc_ids", [])]
        doc_ids_with_evidence = {str(k) for k in evidence_dict.keys()}

        # 1. Real SUPPORT / CONTRADICT pairs from annotated evidence sentences
        for doc_id_str, evidence_groups in evidence_dict.items():
            doc_id = str(doc_id_str)
            doc = corpus_by_id.get(doc_id)
            if doc is None:
                continue
            abstract = doc.get("abstract", [])
            if isinstance(abstract, str):
                abstract = [abstract]  # Handle string abstracts

            for group in evidence_groups:
                sentence_idxs = group.get("sentences", [])
                label = group.get("label", "NEI")  # SUPPORT or CONTRADICT

                # Get evidence sentences
                evidence_parts = []
                for idx in sentence_idxs:
                    if 0 <= idx < len(abstract):
                        evidence_parts.append(abstract[idx])

                evidence_text = " ".join(evidence_parts).strip()
                if evidence_text:
                    pairs.append(
                        {
                            "claim": claim_text,
                            "evidence": evidence_text,
                            "label": label,
                            "source": "annotated",
                        }
                    )

        # 2. NEI pairs: cited but no evidence
        for doc_id in cited_doc_ids:
            if doc_id in doc_ids_with_evidence:
                continue
            doc = corpus_by_id.get(doc_id)
            if doc is None:
                continue
            abstract = doc.get("abstract", [])
            if isinstance(abstract, str):
                abstract = [abstract]
            abstract_text = " ".join(abstract[:3]).strip()
            if abstract_text:
                pairs.append(
                    {
                        "claim": claim_text,
                        "evidence": abstract_text,
                        "label": "NEI",
                        "source": "cited_no_evidence",
                    }
                )

        # 3. Hard-negative NEI pairs: random unrelated documents
        # NOTE: tagged "random_negative" -- these are the EASIEST possible
        # NEI examples (topically unrelated text). If NEI performance is
        # reported only in aggregate, a model can look excellent purely by
        # learning "is this text about the same topic at all" without
        # learning the harder cited_no_evidence distinction. Always check
        # scripts/diagnose_verifier.py's breakdown before trusting an
        # aggregate NEI score.
        for _ in range(negatives_per_claim):
            if not all_doc_ids:
                break

            # Try a few times to get a truly unrelated document
            for _ in range(5):
                random_doc_id = rng.choice(all_doc_ids)
                if random_doc_id not in cited_doc_ids:
                    break

            doc = corpus_by_id.get(random_doc_id)
            if doc is None:
                continue
            abstract = doc.get("abstract", [])
            if isinstance(abstract, str):
                abstract = [abstract]
            abstract_text = " ".join(abstract[:3]).strip()
            if abstract_text:
                pairs.append(
                    {
                        "claim": claim_text,
                        "evidence": abstract_text,
                        "label": "NEI",
                        "source": "random_negative",
                    }
                )

    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/annotations",
        help="Directory to save output CSV files",
    )
    parser.add_argument(
        "--cache_dir", type=str, default="data/cache", help="Where to clone/cache the SciFact repo"
    )
    parser.add_argument(
        "--scifact_data_dir",
        type=str,
        default=None,
        help="Path to existing SciFact data directory "
        "(contains corpus.jsonl, claims_train.jsonl, etc.)",
    )
    parser.add_argument(
        "--negatives_per_claim",
        type=int,
        default=2,
        help="Random unrelated-document NEI pairs per claim",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    # Determine data path
    if args.scifact_data_dir:
        data_path = Path(args.scifact_data_dir)
        # Try to find the actual data directory
        data_path = find_data_directory(data_path)
    else:
        # Try to use default data directory first (for convenience)
        default_path = Path(DEFAULT_DATA_DIR)
        if default_path.exists() and (default_path / "corpus.jsonl").exists():
            data_path = default_path
            print(f"✅ Using default data directory: {data_path}")
        else:
            print("📥 Data not found in default location. Attempting to clone...")
            data_path = clone_scifact(args.cache_dir)

    # Verify required files exist
    required_files = ["corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl"]
    missing_files = []
    for filename in required_files:
        if not (data_path / filename).exists():
            missing_files.append(filename)

    if missing_files:
        print(f"❌ Missing required files: {missing_files}")
        print(f"   Data path: {data_path}")
        print(f"   Available files: {[f.name for f in data_path.glob('*.jsonl')]}")
        print("\n💡 Please provide the correct data directory with --scifact_data_dir")
        print(f"   Example: --scifact_data_dir {data_path}")
        sys.exit(1)

    # Load corpus
    print(f"📂 Loading data from: {data_path}")
    corpus = load_jsonl(data_path / "corpus.jsonl")
    # Handle both int and str doc_ids
    corpus_by_id = {}
    for doc in corpus:
        doc_id = str(doc.get("doc_id", ""))
        corpus_by_id[doc_id] = doc

    print(f"📚 Loaded corpus: {len(corpus_by_id)} documents")

    # Process each split
    for split, filename in [("train", "claims_train.jsonl"), ("dev", "claims_dev.jsonl")]:
        claim_path = data_path / filename
        if not claim_path.exists():
            print(f"⚠️  Skipping {split}: {filename} not found")
            continue

        claims = load_jsonl(claim_path)
        print(f"📄 Loaded {len(claims)} {split} claims")

        pairs = build_pairs(
            claims, corpus_by_id, negatives_per_claim=args.negatives_per_claim, seed=args.seed
        )
        df = pd.DataFrame(pairs)

        print(f"   -> built {len(df)} (claim, evidence, label) pairs")
        if len(df) > 0:
            print(f"   label distribution:\n{df['label'].value_counts().to_string()}")

        os.makedirs(args.output_dir, exist_ok=True)
        out_path = Path(args.output_dir) / f"verifier_pairs_{split}.csv"
        df.to_csv(out_path, index=False)
        print(f"✅ Saved {out_path}\n")


if __name__ == "__main__":
    main()
