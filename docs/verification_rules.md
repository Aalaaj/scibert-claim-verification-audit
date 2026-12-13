# Annotation Guidelines for the Manually Annotated Sets

These are the guidelines used to annotate sentences from research papers for the two manually
annotated sets in this repository:

- **Evaluation set** (`data/annotations/ground_truth.csv`): 1,025 sentences from 17 papers
  (848 of them claims), used for the out-of-domain evaluation of the claim-typing model.
- **Fine-tuning set** (`data/annotations/ground_truth_finetune.csv`): 683 annotated claims from
  7 further papers (666 after removing duplicate and near-duplicate sentences), used for continued
  fine-tuning of the claim-typing model.

All sentences were annotated by a single annotator. A random sample of 200 evaluation sentences was
re-annotated after an interval to estimate label stability (see the accompanying paper, Section 5.1.7
and Appendix J). The source papers are listed in `data/raw/README.md`.

## When labeling, ask these 3 questions

### Question 1: Is this a claim? (`is_claim`)
- **YES (1)** if the sentence makes a factual assertion that could be true or false.
- **NO (0)** if the sentence is organizational ("This paper is organized..."), an acknowledgment
  ("The authors thank..."), or purely descriptive of the paper structure.

### Question 2: What type of claim? (`claim_type`) -- six categories

| Type | Definition | Key indicators |
|------|------------|----------------|
| Performance Comparison | Compares methods or reports numerical results | "achieves X%", "outperforms", "better than", "accuracy" |
| Novelty Claim | Claims of being first or new | "novel", "first", "to our knowledge", "introduces" |
| Statistical Claim | Involves significance or metrics | "p-value", "significant", "correlation", "CI" |
| Research Gap | Identifies limitations or future needs | "limitation", "future work", "remains", "challenge" |
| Methodology Claim | Describes how something was done | "propose", "method", "approach", "trained", "dataset" |
| General Finding | Reports findings without strong signals | "results show", "indicate", "suggest", "found" |

The key indicators are cues, not rules: the label follows what the sentence does in the paper.

### Question 3: How confident are you? (`confidence`)
- **3 (High)**: clear, unambiguous sentence.
- **2 (Medium)**: some ambiguity but reasonable.
- **1 (Low)**: uncertain.

## Examples

| Sentence | is_claim | claim_type | confidence |
|----------|----------|------------|------------|
| "Our model achieves 94.5% accuracy on ImageNet" | 1 | Performance Comparison | 3 |
| "This is the first work to address this problem" | 1 | Novelty Claim | 3 |
| "The difference was significant (p < 0.01)" | 1 | Statistical Claim | 3 |
| "However, this approach has several limitations" | 1 | Research Gap | 3 |
| "We fine-tune BERT using Adam optimizer" | 1 | Methodology Claim | 3 |
| "The results are presented in Table 2" | 1 | General Finding | 2 |
| "This paper is organized as follows" | 0 | (blank) | 3 |
| "The authors declare no competing interests" | 0 | (blank) | 3 |

## Mapping to the three classes used by the claim-typing model

The model predicts three classes (Method / Background / Result), following the label set of SciCite
(Cohan et al., 2019). The six annotation categories are mapped to them by what the sentence does in
the paper:

| Annotation category | Model class |
|---|---|
| Performance Comparison | Result |
| Statistical Claim | Result |
| Novelty Claim | Method |
| Methodology Claim | Method |
| Research Gap | Background |
| General Finding | Background |

- **Method**: sentences that state what the authors did or introduce as new.
- **Background**: sentences that set the context for the work by stating a gap or an established fact.
- **Result**: sentences that report an outcome, comparative or quantitative.

Two assignments are judgements rather than definitions: Novelty Claim is grouped with Method because
it states the contribution and not an outcome, and General Finding is grouped with Background because
it states something taken as known. These are also the boundaries where most disagreements and typing
errors occur (see the accompanying paper, Sections 5.1.6 and 5.1.7).

SciCite itself labels the intent of a citing sentence toward the cited work, which is not the same
construct as the claim-level categories above; this difference and its effect on out-of-domain
accuracy are analysed in the accompanying paper (Section 5.1.3).