# data/raw -- Source Papers for the Annotated Sets

This folder contains the full-text PDFs of the research papers from which the manually annotated
sentence sets were drawn:

1. **Evaluation set (17 papers)** -- the source of the 1,025 manually annotated sentences in
   `data/annotations/ground_truth.csv` (848 claims), used for the out-of-domain evaluation of the
   claim-typing model (Section 3.3.3 and Appendix K of the accompanying paper).
2. **Fine-tuning set (7 papers)** -- the source of the 666 claims in
   `data/annotations/ground_truth_finetune.csv`, used for continued fine-tuning of the typing model
   (Appendix C of the accompanying paper).

The two sets of papers do not overlap: no paper, and no sentence, appears in both.

**Note:** the CSV files contain the complete, standalone sentence-level annotations and do **not**
require these PDFs to reproduce the tables in the paper. Where licenses permit, the PDFs are included
for transparency, so that every annotated sentence can be checked against its source.

## License status

Each paper's license was checked from the license/copyright statement printed on the article (or, for
arXiv preprints, the license field on the paper's arXiv abstract page) and is recorded in the tables
below. A PDF is included in this repository only when its license permits redistribution (for
example CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA, CC BY-NC-ND or CC0). Papers whose license does not
permit redistribution (for example the arXiv non-exclusive distribution license) are listed by title
and link only, and their PDFs are not included. Copyright in each paper remains with its authors and
publisher; each paper should be credited when cited or excerpted.

### Evaluation papers (17) -- `data/raw/`

| # | File | Venue | License | Notes | PDF included? |
|---|---|---|---|---|---|
| 1 | Artificial_Intelligence_in_Research_Methodology_Op.pdf | International Journal of Integrative Studies (IJIS) | CC BY 4.0 | Unrestricted reuse with attribution | Yes |
| 2 | Augmented intelligence An emerging paradigm for AI in healthcare.pdf | Annals, Academy of Medicine Singapore | CC BY-NC-SA 4.0 | Non-commercial use only; adaptations must be shared under the same license | Yes |
| 3 | Automated Justification Production for Claim Veracity in Fact Checking A Survey on Architectures and Approaches.pdf | ACL Anthology | CC BY 4.0 | Unrestricted reuse with attribution | Yes |
| 4 | Challenges and Solutions in Integrating AI with Legacy Inventory Systems.pdf | International Journal for Research in Applied Science & Engineering Technology (IJRASET) | CC BY 4.0 | Unrestricted reuse with attribution | Yes |
| 5 | Check-worthy claim detection across topics.pdf | PeerJ Computer Science | CC BY 4.0 | Unrestricted reuse with attribution | Yes |
| 6 | Claim Verification in the Age of Large Language Models A Survey.pdf | arXiv | CC BY 4.0 (arXiv) | Unrestricted reuse with attribution | Yes |
| 7 | Comparison of basic Information Retrieval Models.pdf | IJERT | CC BY 4.0 | Unrestricted reuse with attribution | Yes |
| 8 | Cyberbullying Detection in Syrian Slang on Social Media by using Data Mining.pdf | IJERT | CC BY 4.0 | Unrestricted reuse with attribution | Yes |
| 9 | Decoding Alignment without Encoding Alignment A critique of similarity analysis in neuroscience.pdf | arXiv | CC BY 4.0 (arXiv) | Unrestricted reuse with attribution | Yes |
| 10 | Ethical Governance Of AI Applications In Biomedical Research A Managerial Perspective On Risk Responsibility And Regulation.pdf | African Journal of Biomedical Research | CC BY-NC 4.0 | Non-commercial use only; requires the credit line "This article has been published in the African Journal of Biomedical Research" | Yes |
| 11 | NEWSCLAIMS A New Benchmark for Claim Detection from News.pdf | arXiv | CC BY 4.0 (arXiv) | Unrestricted reuse with attribution | Yes |
| 12 | OncoTraj a public benchmark for longitudinal resistance prediction in EGFR-mutant non-small-cell lung cancer on osimertinib.pdf | arXiv | CC BY 4.0 (arXiv) | Unrestricted reuse with attribution | Yes |
| 13 | Probabilistic storyline attribution using machine learning.pdf | arXiv | CC BY-SA 4.0 (arXiv) | Unrestricted reuse with attribution; adaptations must be shared under the same license | Yes |
| 14 | Propositional claim detection a task and dataset.pdf | Journal of Computational Social Science (Springer) | CC BY 4.0 | Unrestricted reuse with attribution | Yes |
| 15 | Retrieval augmented scientific claim verification.pdf | Database (Oxford University Press) | CC BY 4.0 (journal is fully OA) | Unrestricted reuse with attribution | Yes |
| 16 | The Atacama Cosmology Telescope Probing new signatures of ultralight axions with gravitational lensing.pdf | arXiv | CC BY 4.0 (arXiv) | Unrestricted reuse with attribution | Yes |
| 17 | Valsci an open-source, self-hostable.pdf | BMC Bioinformatics | CC BY 4.0 | Unrestricted reuse with attribution | Yes |

### Fine-tuning papers (7) -- `data/raw_finetune/`

| # | File | Venue | License | Notes | PDF included? |
|---|---|---|---|---|---|
| 1 | Do Large Language Models Know Colombian Law | arXiv | arXiv non-exclusive distribution license | PDF not included; see https://arxiv.org/abs/2610.03639v1 | No |
| 2 | JUMPING THE LINE EXPLOITING LENGTH PREDICTIONS | arXiv | CC0 1.0 | Public-domain dedication; no restrictions | Yes |
| 3 | Benchmarking Candidate Coverage in Typed Decision Models | arXiv | arXiv non-exclusive distribution license | PDF not included; see https://arxiv.org/abs/2610.03387v1 | No |
| 4 | Native language identification from text | PeerJ Computer Science | CC BY 4.0 | Unrestricted reuse with attribution | Yes |
| 5 | Does AI-Encoded Meaning Align with Human Meaning | DCMI-2026 Seoul, South Korea Proceedings | CC BY 4.0 | Unrestricted reuse with attribution | Yes |
| 6 | Accurate and explainable ICD-10-CM diagnosis coding through multi-stage model adaptation and evidence-guided verification | PeerJ Computer Science | CC BY 4.0 | Unrestricted reuse with attribution | Yes |
| 7 | Comparing DXA and MRI body composition measurements in cross-sectional and longitudinal cohorts | Communications Medicine, a Nature Portfolio journal | CC BY-NC-ND 4.0 | Attribution-NonCommercial-NoDerivatives 4.0 International | Yes |

## Notes

**NonCommercial-licensed papers (evaluation #2 and #10; fine-tuning #7):** Redistribution here is non-commercial
academic use, which these licenses permit. If this repository or its Zenodo archive is ever used
commercially, these files would need to be reconsidered.

**ShareAlike papers (evaluation #13):** ShareAlike only obligates derivative works (for example a
modified or excerpted version) to carry the same license; the unmodified PDF is redistributed here
as-is, so no additional obligation applies.

**Required attribution (evaluation #10):** must be credited as "This article has been published in
the African Journal of Biomedical Research" wherever this paper is cited or excerpted.

**NoDerivatives paper (fine-tuning #7, CC BY-NC-ND 4.0):** the unmodified PDF is redistributed
as-is for non-commercial use; no modified or adapted version of it is distributed. Short sentences
from the paper appear in `ground_truth_finetune.csv` as quotations for research.

**Papers without an open license:** any paper whose license does not permit redistribution is listed
by title and DOI only, and its PDF is not included.