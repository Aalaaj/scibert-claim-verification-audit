"""Dataset preparation for training"""

import pandas as pd
import json
from datasets import Dataset, DatasetDict
from typing import Tuple, Optional
import requests


def download_scifact() -> Tuple[list, list]:  # Downloads SciFact dataset
    """Download SciFact dataset from GitHub"""
    train_url = "https://raw.githubusercontent.com/allenai/scifact/master/data/claims_train.jsonl"
    dev_url = "https://raw.githubusercontent.com/allenai/scifact/master/data/claims_dev.jsonl"

    def load_jsonl(url):
        response = requests.get(url)
        return [json.loads(line) for line in response.text.strip().split("\n") if line]

    train_claims = load_jsonl(train_url)
    dev_claims = load_jsonl(dev_url)

    print(f"Downloaded {len(train_claims)} training claims")
    print(f"Downloaded {len(dev_claims)} dev claims")

    return train_claims, dev_claims


def prepare_claim_detection_data(
    train_path: str = "data/annotations/scicite_train.csv",
    dev_path: str = "data/annotations/scicite_dev.csv",
    test_path: str = "data/annotations/scicite_test.csv",
) -> DatasetDict:
    """
    Prepare data for claim-type classification using SciCite's 3-class
    taxonomy (Method, Background, Result) rather than the original
    6-class custom scheme -- see scripts/prepare_scicite_data.py for why
    and how this data is produced (11,020 real, human-annotated
    instances, no manual labeling required).

    Expected CSV columns: text, label (label: 0/1/2 per SciCite's own
    encoding -- see prepare_scicite_data.py for the exact mapping used).
    """
    import os

    for path in (train_path, dev_path, test_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Expected SciCite CSV at '{path}' but it's missing. "
                f"Generate it first with:\n"
                f"    python scripts/prepare_scicite_data.py"
            )

    train_df = pd.read_csv(train_path).dropna(subset=["text", "label"])
    dev_df = pd.read_csv(dev_path).dropna(subset=["text", "label"])
    test_df = pd.read_csv(test_path).dropna(subset=["text", "label"])

    return DatasetDict(
        {
            "train": Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False),
            "validation": Dataset.from_pandas(dev_df[["text", "label"]], preserve_index=False),
            "test": Dataset.from_pandas(test_df[["text", "label"]], preserve_index=False),
        }
    )


def prepare_verifier_data(
    train_path: Optional[str] = "data/annotations/verifier_pairs_train.csv",
    dev_path: Optional[str] = "data/annotations/verifier_pairs_dev.csv",
    random_negative_cap_multiplier: float = 2.0,
    seed: int = 42,
) -> DatasetDict:
    """
    Prepare (claim, evidence) -> SUPPORT/CONTRADICT/NEI data for the
    entailment verifier.

    IMPORTANT: unlike claim-type classification, verification cannot be
    learned from the claim text alone -- the label depends on what
    evidence is available. So this function expects the paired CSVs
    produced by scripts/prepare_scifact_verifier_data.py, with columns:
        claim, evidence, label   (label in {SUPPORT, CONTRADICT, NEI})

    Run that script first:
        python scripts/prepare_scifact_verifier_data.py

    We use SciFact's own train/dev split rather than re-splitting
    ourselves (train_path -> train set; dev_path -> split further into
    validation/test), since SciFact's test set has no public labels and
    can't be used for supervised evaluation.
    """
    import os

    if not os.path.exists(train_path) or not os.path.exists(dev_path):
        raise FileNotFoundError(
            f"Expected paired training data at '{train_path}' and "
            f"'{dev_path}', but at least one is missing. Generate them "
            f"first with:\n"
            f"    python scripts/prepare_scifact_verifier_data.py"
        )

    train_df = pd.read_csv(train_path)
    dev_df = pd.read_csv(dev_path)

    # --- Rebalance TRAIN ONLY: cap the easy `random_negative` NEI subset ---
    # 82% of NEI rows are `random_negative` (topically unrelated pairs a
    # model can solve by pattern-matching "these are about different
    # things"), while only 18% are `cited_no_evidence` -- the harder case
    # that actually resembles real Semantic Scholar retrieval noise (see
    # scripts/diagnose_verifier.py). Training on the raw mix rewards the
    # easy shortcut and is the most likely cause of last time's inflated
    # NEI=1.00 score. dev/test are left untouched -- evaluation should
    # still reflect the true, harder distribution.
    if "source" in train_df.columns:
        is_random_neg = train_df["source"] == "random_negative"
        cited_no_evidence_count = (train_df["source"] == "cited_no_evidence").sum()
        cap = int(cited_no_evidence_count * random_negative_cap_multiplier)
        random_neg_rows = train_df[is_random_neg]
        if len(random_neg_rows) > cap:
            keep_random_neg = random_neg_rows.sample(n=cap, random_state=seed)
            train_df = pd.concat([train_df[~is_random_neg], keep_random_neg], ignore_index=True)
            print(
                f"⚖️  Rebalanced train NEI: capped 'random_negative' at {cap} "
                f"rows ({random_negative_cap_multiplier}x cited_no_evidence's "
                f"{cited_no_evidence_count}), dropped "
                f"{len(random_neg_rows) - cap} easy examples."
            )

    label_map = {"SUPPORT": 0, "CONTRADICT": 1, "NEI": 2}
    for df in (train_df, dev_df):
        df.dropna(subset=["claim", "evidence", "label"], inplace=True)
        df["label"] = df["label"].map(label_map)
    train_df = train_df.dropna(subset=["label"])
    dev_df = dev_df.dropna(subset=["label"])
    train_df["label"] = train_df["label"].astype(int)
    dev_df["label"] = dev_df["label"].astype(int)

    # Keep `source` (random_negative / cited_no_evidence / annotated) so
    # downstream consumers -- the train-set rebalancing above, and
    # app.py's verification panel / scripts/diagnose_verifier.py -- can
    # still tell easy vs. hard negatives apart after this point.
    cols = ["claim", "evidence", "label"]
    if "source" in train_df.columns:
        cols = cols + ["source"]

    train_dataset = Dataset.from_pandas(train_df[cols], preserve_index=False)
    dev_dataset = Dataset.from_pandas(dev_df[cols], preserve_index=False)

    # Split SciFact's dev set 50/50 into validation (used for early
    # stopping / model selection during training) and a held-out test set
    # (used only once, for the final reported numbers).
    dev_split = dev_dataset.train_test_split(test_size=0.5, seed=42)

    return DatasetDict(
        {
            "train": train_dataset,
            "validation": dev_split["train"],
            "test": dev_split["test"],
        }
    )
