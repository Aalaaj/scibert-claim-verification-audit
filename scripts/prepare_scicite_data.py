"""
Download SciCite (Cohan et al., 2019) and save it as train/dev/test CSVs
for the claim-type classifier.

IMPORTANT -- why this downloads directly from AI2 instead of via
`datasets.load_dataset("allenai/scicite")`
-------------------------------------------------------------------------
allenai/scicite on HuggingFace uses an old-style loading SCRIPT
(scicite.py), and as of `datasets` library v4.0+, dataset loading
scripts are no longer supported at all (not even with
trust_remote_code=True -- that flag itself was removed for exactly this
reason). This is a permanent breaking change on HuggingFace's side for
this specific dataset, not a transient error.

Rather than fight that, this script downloads directly from the source
scicite.py itself points to: a tarball hosted by AI2 on S3, containing
train.jsonl/dev.jsonl/test.jsonl. This is more robust precisely because
it doesn't depend on the `datasets` library's dataset-script mechanism
at all.

Why this replaces the custom 6-class taxonomy
------------------------------------------------
The thesis originally defined 6 custom claim types (Performance
Comparison, Novelty Claim, Statistical Claim, Research Gap, Methodology
Claim, General Finding). No public dataset exists for that exact scheme,
and manually labeling >10,000 examples for it is not feasible for a
single-author thesis. SciCite is a standard, citable, 11,020-instance
benchmark for a closely related task (citation-intent classification)
with 3 classes:

    background  - the cited work provides background/context
    method      - the citing paper uses a method/tool/dataset from
                  the cited work
    result      - the citing paper compares or contrasts its own
                  results/findings with the cited work

Adopting this taxonomy means Chapter 3's `claim_type` set becomes these
3 classes, and `num_labels` drops from 6 to 3 throughout the codebase.

Usage
-----
    python scripts/prepare_scicite_data.py --output_dir data/annotations
"""

import argparse
import io
import json
import os
import tarfile

import pandas as pd
import requests

SCICITE_TARBALL_URL = "https://s3-us-west-2.amazonaws.com/ai2-s2-research/scicite/scicite.tar.gz"

# Matches scicite.py's own ClassLabel encoding exactly:
# datasets.features.ClassLabel(names=["method", "background", "result"])
LABEL_TO_ID = {"method": 0, "background": 1, "result": 2}


def download_and_extract(cache_dir: str = "data/cache") -> dict:
    """Download the SciCite tarball once and return {split: [json rows]}."""
    os.makedirs(cache_dir, exist_ok=True)
    tarball_path = os.path.join(cache_dir, "scicite.tar.gz")

    if not os.path.exists(tarball_path):
        print(f"⬇️  Downloading {SCICITE_TARBALL_URL} ...")
        response = requests.get(SCICITE_TARBALL_URL, timeout=60, stream=True)
        response.raise_for_status()
        with open(tarball_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("✅ Download complete.")
    else:
        print(f"✅ Using cached tarball at {tarball_path}")

    splits = {}
    with tarfile.open(tarball_path, "r:gz") as tar:
        for split_name, member_name in [
            ("train", "scicite/train.jsonl"),
            ("dev", "scicite/dev.jsonl"),
            ("test", "scicite/test.jsonl"),
        ]:
            member = tar.extractfile(member_name)
            if member is None:
                raise RuntimeError(
                    f"'{member_name}' not found inside the tarball -- "
                    f"AI2 may have changed the archive layout. Check "
                    f"https://huggingface.co/datasets/allenai/scicite/blob/main/scicite.py "
                    f"for the current expected paths."
                )
            rows = []
            for line in io.TextIOWrapper(member, encoding="utf-8"):
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
            splits[split_name] = rows
            print(f"📄 {split_name}: {len(rows)} rows")

    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=str, default="data/annotations")
    parser.add_argument("--cache_dir", type=str, default="data/cache")
    args = parser.parse_args()

    splits = download_and_extract(args.cache_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    for split_name, rows in splits.items():
        records = []
        for d in rows:
            label_str = str(d.get("label", "")).lower()
            if label_str not in LABEL_TO_ID:
                continue  # skip malformed rows rather than crash
            records.append(
                {
                    "text": d.get("string", ""),
                    "label": LABEL_TO_ID[label_str],
                }
            )

        df = pd.DataFrame(records).dropna(subset=["text"])
        df = df[df["text"].str.strip() != ""]

        out_path = os.path.join(args.output_dir, f"scicite_{split_name}.csv")
        df.to_csv(out_path, index=False)

        label_names = {v: k for k, v in LABEL_TO_ID.items()}
        print(f"✅ Saved {out_path} ({len(df)} rows)")
        print(
            f"   label distribution:\n"
            f"{df['label'].value_counts().rename(index=label_names).to_string()}"
        )


if __name__ == "__main__":
    main()
