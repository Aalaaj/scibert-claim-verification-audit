"""
Evidence-format control for the claim-evidence verifier.

Question
--------
In the SciFact-derived training pairs, NEI evidence is the first three sentences of an abstract
(about 70 words), while SUPPORT/CONTRADICT evidence is the annotated rationale (about 31 words).
Evidence length alone separates NEI from the other labels with an AUC of about 0.94. This script
asks whether the verifier recognises insufficient evidence, or mainly this difference in format.

What it does (inference only, no retraining)
--------------------------------------------
It rebuilds the evaluation pairs of the held-out TEST half of SciFact dev (the same 50/50 split
as training/dataset.py: test_size=0.5, seed=42) under four conditions and scores the existing
verifier on each:

  original         the pairs as used in the paper (control; should reproduce the reported numbers)
  nei_matched      NEI evidence replaced by 1-2 sentences of the same abstract whose length matches
                   the SUPPORT/CONTRADICT evidence (random choice of sentences)
  nei_matched_hard same, but choosing the length-matched sentences MOST similar to the claim
                   (TF-IDF cosine), i.e. topically relevant NEI evidence
  annot_padded     SUPPORT/CONTRADICT evidence padded with other sentences of the same abstract to
                   the NEI length (labels unchanged): tests whether long evidence is pushed to NEI

For every condition it also reports the AUC of evidence length for "NEI vs not NEI"
(about 0.5 means the length shortcut has been removed).

Usage (run from the repository root, in the environment used for the paper)
-------------------------------------------------------------------------
    python scripts/length_matched_nei_eval.py --model_path models/verifier

    # check the data construction without a model (uses a length-only stand-in predictor)
    python scripts/length_matched_nei_eval.py --dry_run

Outputs (in --out_dir, default sensitivity_nei_format/)
-----------------------------------------------------
    summary.csv / summary.md   one row per condition
    predictions_<condition>.csv
    constructed_pairs.csv      the constructed pairs, so they can be inspected and released
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

LABELS = ["SUPPORT", "CONTRADICT", "NEI"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def nwords(text):
    return len(str(text).split())


# ----------------------------------------------------------------------------------------
# 1. The held-out test half, exactly as in training/dataset.py
# ----------------------------------------------------------------------------------------
def load_test_half(dev_csv):
    from datasets import Dataset

    dev_df = pd.read_csv(dev_csv)
    dev_df.dropna(subset=["claim", "evidence", "label"], inplace=True)
    dev_df["label"] = dev_df["label"].map(LABEL2ID)
    dev_df = dev_df.dropna(subset=["label"])
    dev_df["label"] = dev_df["label"].astype(int)
    cols = ["claim", "evidence", "label", "source"]
    ds = Dataset.from_pandas(dev_df[cols], preserve_index=False)
    split = ds.train_test_split(test_size=0.5, seed=42)  # same call as prepare_verifier_data()
    test = split["test"].to_pandas()
    test["label_name"] = test["label"].map(dict(enumerate(LABELS)))
    return test


# ----------------------------------------------------------------------------------------
# 2. Link every test pair back to its abstract
# ----------------------------------------------------------------------------------------
def build_lookups(corpus, dev_claims):
    docs = {}
    first3 = {}
    for d in corpus:
        sents = d["abstract"] if isinstance(d["abstract"], list) else [d["abstract"]]
        docs[str(d["doc_id"])] = sents
        key = " ".join(sents[:3]).strip()
        first3.setdefault(key, str(d["doc_id"]))

    annotated = {}  # (claim, rationale text) -> (doc_id, sentence indices)
    for c in dev_claims:
        for doc_id, groups in c.get("evidence", {}).items():
            sents = docs.get(str(doc_id))
            if sents is None:
                continue
            for g in groups:
                idx = [i for i in g["sentences"] if 0 <= i < len(sents)]
                text = " ".join(sents[i] for i in idx).strip()
                if text:
                    annotated[(c["claim"], text)] = (str(doc_id), idx)
    return docs, first3, annotated


# ----------------------------------------------------------------------------------------
# 3. Constructing the control conditions
# ----------------------------------------------------------------------------------------
def windows(sents):
    """All windows of 1 or 2 adjacent sentences with their text."""
    out = []
    for i in range(len(sents)):
        out.append((i, sents[i].strip()))
        if i + 1 < len(sents):
            out.append((i, (sents[i] + " " + sents[i + 1]).strip()))
    return [(i, t) for i, t in out if t]


def pick_matched(sents, target, claim, rng, vec=None, hard=False, tol=0.3):
    cands = windows(sents)
    if not cands:
        return " ".join(sents).strip()
    close = [t for _, t in cands if abs(nwords(t) - target) <= tol * target]
    if not close:  # fall back to the closest lengths
        order = sorted(cands, key=lambda c: abs(nwords(c[1]) - target))[:3]
        close = [t for _, t in order]
    if hard and vec is not None and len(close) > 1:
        m = vec.transform([claim] + close)
        sims = (m[1:] @ m[0].T).toarray().ravel()
        return close[int(np.argmax(sims))]
    return close[int(rng.integers(len(close)))]


def pad_annotated(sents, idx, target):
    """Add non-rationale sentences (abstract order, from the start) until the target length."""
    chosen = set(idx)
    text = " ".join(sents[i] for i in sorted(chosen))
    for i in range(len(sents)):
        if nwords(text) >= target:
            break
        if i not in chosen:
            chosen.add(i)
            text = " ".join(sents[j] for j in sorted(chosen))
    return text


def construct(test, docs, first3, annotated, seed):
    rng = np.random.default_rng(seed)
    corpus_text = [" ".join(s) for s in docs.values()]
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(corpus_text)

    sc_len = test.loc[test.label_name != "NEI", "evidence"].map(nwords).to_numpy()
    nei_len = test.loc[test.label_name == "NEI", "evidence"].map(nwords).to_numpy()
    rows, missing = [], 0
    for r in test.itertuples():
        base = dict(claim=r.claim, label=r.label_name, source=r.source, evidence_original=r.evidence)
        if r.label_name == "NEI":
            doc_id = first3.get(r.evidence.strip())
            if doc_id is None:
                missing += 1
                continue
            sents = docs[doc_id]
            target = float(rng.choice(sc_len))
            base["doc_id"] = doc_id
            base["evidence_matched"] = pick_matched(sents, target, r.claim, rng, vec, hard=False)
            base["evidence_matched_hard"] = pick_matched(sents, target, r.claim, rng, vec, hard=True)
            base["evidence_padded"] = r.evidence
        else:
            hit = annotated.get((r.claim, r.evidence.strip()))
            if hit is None:
                missing += 1
                continue
            doc_id, idx = hit
            sents = docs[doc_id]
            target = float(rng.choice(nei_len))
            base["doc_id"] = doc_id
            base["evidence_matched"] = r.evidence
            base["evidence_matched_hard"] = r.evidence
            base["evidence_padded"] = pad_annotated(sents, idx, target)
        rows.append(base)
    df = pd.DataFrame(rows)
    print(f"Constructed {len(df)} pairs ({missing} test pairs could not be linked to an abstract and were skipped).")
    return df


# ----------------------------------------------------------------------------------------
# 4. Scoring
# ----------------------------------------------------------------------------------------
def make_predictor(args):
    if args.dry_run:
        def predict(claims, evidences):
            # stand-in "shortcut" model: long evidence -> NEI, otherwise SUPPORT
            return np.array([2 if nwords(e) > 50 else 0 for e in evidences])
        return predict

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path).to(dev).eval()

    @torch.no_grad()
    def predict(claims, evidences):
        out = []
        for i in range(0, len(claims), args.batch_size):
            enc = tok(list(claims[i:i + args.batch_size]), list(evidences[i:i + args.batch_size]),
                      truncation=True, padding=True, max_length=args.max_len, return_tensors="pt").to(dev)
            out.append(model(**enc).logits.argmax(-1).cpu().numpy())
        return np.concatenate(out)
    return predict


def score(df, ev_col, predict, tag):
    y = df["label"].map(LABEL2ID).to_numpy()
    pred = predict(df["claim"].tolist(), df[ev_col].tolist())
    out = df[["claim", "label", "source", ev_col]].copy()
    out["pred"] = [LABELS[p] for p in pred]
    out.to_csv(Path(tag).with_suffix(".csv"), index=False)

    is_nei = (y == 2)
    lens = df[ev_col].map(nwords).to_numpy()
    res = {
        "n": len(df),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0),
        "NEI_recall_all": float((pred[is_nei] == 2).mean()),
        "NEI_recall_cited_no_evidence": float((pred[is_nei & (df.source == "cited_no_evidence").to_numpy()] == 2).mean()),
        "NEI_recall_random_negative": float((pred[is_nei & (df.source == "random_negative").to_numpy()] == 2).mean()),
        "NEI_precision": float((y[pred == 2] == 2).mean()) if (pred == 2).any() else float("nan"),
        "SUPPORT_f1": f1_score(y, pred, labels=[0], average="macro", zero_division=0),
        "CONTRADICT_f1": f1_score(y, pred, labels=[1], average="macro", zero_division=0),
        "SC_predicted_NEI_rate": float((pred[~is_nei] == 2).mean()),
        "length_AUC_NEI_vs_rest": float(roc_auc_score(is_nei.astype(int), lens)),
        "mean_words_NEI": float(lens[is_nei].mean()),
        "mean_words_SC": float(lens[~is_nei].mean()),
    }
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", default="models/verifier")
    ap.add_argument("--dev_csv", default="data/annotations/verifier_pairs_dev.csv")
    ap.add_argument("--scifact_dir", default="data/scifact/data")
    ap.add_argument("--out_dir", default="sensitivity_nei_format")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--dry_run", action="store_true", help="no model: length-only stand-in predictor")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    test = load_test_half(args.dev_csv)
    print(f"Test half: {len(test)} pairs  {test.label_name.value_counts().to_dict()}")
    sd = Path(args.scifact_dir)
    docs, first3, annotated = build_lookups(load_jsonl(sd / "corpus.jsonl"), load_jsonl(sd / "claims_dev.jsonl"))
    df = construct(test, docs, first3, annotated, args.seed)
    df.to_csv(out / "constructed_pairs.csv", index=False)

    predict = make_predictor(args)
    conditions = {
        "original": "evidence_original",
        "nei_matched": "evidence_matched",
        "nei_matched_hard": "evidence_matched_hard",
        "annot_padded": "evidence_padded",
    }
    rows = []
    for name, col in conditions.items():
        r = score(df, col, predict, out / f"predictions_{name}")
        r["condition"] = name
        rows.append(r)
        print(f"{name:18s} acc={r['accuracy']:.3f} macroF1={r['macro_f1']:.3f} "
              f"NEI recall (cited_no_evidence)={r['NEI_recall_cited_no_evidence']:.3f} "
              f"NEI recall (random)={r['NEI_recall_random_negative']:.3f} "
              f"S/C->NEI={r['SC_predicted_NEI_rate']:.3f} lenAUC={r['length_AUC_NEI_vs_rest']:.3f}")
    summary = pd.DataFrame(rows).set_index("condition").round(3)
    summary.to_csv(out / "summary.csv")
    cols = list(summary.columns)
    md = ["| condition | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in summary.iterrows():
        md.append("| " + str(idx) + " | " + " | ".join(str(v) for v in row.tolist()) + " |")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote results to {out}/")


if __name__ == "__main__":
    main()