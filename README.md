# scibert-claim-verification-audit

Code, data and control scripts for a study of two SciBERT components for scientific claim analysis:

1. **Claim typing**: classify a claim as Method, Background or Result (trained on SciCite, evaluated on 848 claims annotated from 17 full papers, then fine-tuned on 666 claims from seven further papers).
2. **Claim–evidence verification**: classify a (claim, evidence) pair as SUPPORT, CONTRADICT or NEI on SciFact-derived pairs, with controlled **evidence-length** tests, **length-matched retraining**, and a TF-IDF retrieve-then-verify pipeline scored with the official SciFact evaluator.

Main findings: in the SciFact-derived pairs, NEI evidence is about twice as long as annotated evidence (length-only AUC 0.945); the original verifier's NEI recall on its hardest subset falls from 0.981 to 0.093 when NEI evidence is length-matched, and retraining with length-matched NEI evidence keeps accuracy (0.865 ± 0.016 under the control, three seeds) and raises pipeline abstract label-only F1 from 0.199 to 0.333 ± 0.036.

## Repository layout

| Path | Content |
|---|---|
| `training/` | Fine-tuning code (`train_claim_detector.py`, `finetune_claim_detector.py`, `train_verifier.py`, `dataset.py`) |
| `src/models/` | Model wrappers used for inference (`claim_detector.py`, `verifier.py`) |
| `scripts/` | Data preparation, evaluation, sensitivity and figure scripts |
| `scripts/generate/` | Scripts that produce the paper's figures |
| `evaluator/eval.py` | Official SciFact evaluator (Wadden et al., 2020) |
| `data/annotations/` | Annotated claims (17 papers), fine-tuning claims, SciCite splits, SciFact-derived verifier pairs, retrieval outputs |
| `sensitivity_nei_cap/` | Random-negative cap sweep (three seeds) |
| `sensitivity_nei_format/` | Evidence-length controls and length-matched retraining results |
| `sensitivity_lopo/` | Leave-one-paper-out typing results |
| `sensitivity_retrieval/`, `sensitivity_topk/` | Retriever and retrieval-depth analyses |
| `error_analysis/` | Error analyses for both models |
| `docs/` | Additional documentation |

Trained model checkpoints are **not** stored in the repository. See "Models" below.

## Installation

```bash
git clone <repository-url>
cd scibert-claim-verification-audit
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.10.11, PyTorch 2.5.1 and Transformers 4.57.6 for local runs; the length-matched retraining used PyTorch 2.14.1+cu130, Transformers 5.24.1, Accelerate 1.16.0 and scikit-learn 1.6.1 on a Google Colab T4 GPU (see Table 11 of the paper). Replace the pins in `requirements.txt` with the output of `pip freeze` from your own environment before release.

## Data

- SciFact (Wadden et al., 2020): download the corpus and claims into `data/scifact/data/` (`corpus.jsonl`, `claims_train.jsonl`, `claims_dev.jsonl`).
- SciCite (Cohan et al., 2019): prepared with `scripts/prepare_scicite_data.py`.
- Annotated claims: `data/annotations/ground_truth.csv` (848 claims from 17 papers) and `ground_truth_finetune.csv` (666 claims from seven further papers). `data/raw/README.md` describes how the source papers must be obtained; the PDFs are not redistributed.
- Verifier pairs: `data/annotations/verifier_pairs_train.csv` and `verifier_pairs_dev.csv`, built by `scripts/prepare_scifact_verifier_data.py`.

## Reproducing the results

Run all commands from the repository root. Add `--help` to any script to see its options.

**Verifier pairs and training**

```bash
python scripts/prepare_scifact_verifier_data.py
python -m training.train_verifier                      # original verifier -> models/verifier
python scripts/sweep_nei_cap.py --caps 1 2 4 none --seeds 42 43 44
```

**Evidence-length controls (original verifier)**

```bash
python scripts/length_matched_nei_eval.py --model_path models/verifier
```
Writes `sensitivity_nei_format/summary.{csv,md}` for the four conditions (original, NEI length-matched, claim-relevant, SUPPORT/CONTRADICT padded).

**Length-matched retraining (three seeds)**

```bash
python scripts/train_verifier_length_matched.py --seeds 42 43 44
```
Writes `sensitivity_nei_format/retrained/` and checkpoints `models/verifier_length_matched_seed{42,43,44}/`. Use `--build_only` to inspect the length-matched training pairs without training.

**Retrieve-verify pipeline**

```bash
python scripts/retrieve_evidence.py --split dev --k 3

# original verifier
python scripts/generate_pipeline_predictions.py --split dev
python evaluator/eval.py --labels_file data/scifact/data/claims_dev.jsonl \
    --preds_file data/annotations/pipeline_predictions_dev.jsonl --verbose

# length-matched verifier, one run per seed
for s in 42 43 44; do
  python scripts/generate_pipeline_predictions.py --split dev \
      --model_path models/verifier_length_matched_seed$s --tag _lm$s
  python evaluator/eval.py --labels_file data/scifact/data/claims_dev.jsonl \
      --preds_file data/annotations/pipeline_predictions_dev_lm$s.jsonl \
      --metrics_output_file data/annotations/pipeline_metrics_dev_lm$s.json --verbose
done
```

**Claim typing**

```bash
python -m training.train_claim_detector
python scripts/evaluate_bert_typing_ground_truth.py
python -m training.finetune_claim_detector
python scripts/lopo_typing.py            # leave-one-paper-out
python scripts/compute_intra_annotator_kappa.py
```

**Retrieval-depth and retriever analyses**

```bash
python scripts/sweep_retrieval_topk.py
python scripts/baseline_and_bm25.py
python scripts/oracle_bm25_verifier.py
```

**Figures**: scripts in `scripts/generate/` (the figure numbers in file names may differ from the paper's numbering).

## Models

Checkpoints are not included because of their size. They can be re-created with the commands above, or requested from the corresponding author. Base model: `allenai/scibert_scivocab_uncased`.

## Notes on the results

- Original verifier: single training run. Retrained verifier and cap sweep: seeds 42, 43, 44, reported as mean ± SD.
- Development pairs are split at random between validation and test halves, so test claims can also occur in the validation half; see the paper's Limitations.
- GPU runs are not bit-for-bit reproducible across runtimes: an earlier run with the same seeds on a different Colab runtime differed by at most 0.025 from the reported numbers.


## Citation

If you use this code or the annotations, please cite:

> Aljaddoaa, A. M., & Almustafa, M. M. (2026). Auditing an Evidence-Length Shortcut in SciBERT Claim Verification, with Out-of-Domain Claim Typing.

Please also cite the underlying datasets where relevant: Cohan et al. (2019) for SciCite and
Wadden et al. (2020) for SciFact.

## License & Contributions

Code is released under the MIT License -- see `LICENSE`. The source papers in `data/raw/` and
`data/raw_finetune/` keep their own licenses (see `data/raw/README.md`).

This repository accompanies a manuscript that is under review. External contributions are not actively
sought during review, but issues and questions are welcome via the repository's Issues tab.