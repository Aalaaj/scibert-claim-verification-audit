| condition | n | accuracy | macro_f1 | NEI_recall_all | NEI_recall_cited_no_evidence | NEI_recall_random_negative | NEI_precision | SUPPORT_f1 | CONTRADICT_f1 | SC_predicted_NEI_rate | length_AUC_NEI_vs_rest | mean_words_NEI | mean_words_SC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 535.0 | 0.875 | 0.716 | 0.997 | 0.981 | 1.0 | 1.0 | 0.691 | 0.459 | 0.0 | 0.945 | 68.631 | 30.71 |
| nei_matched | 535.0 | 0.376 | 0.355 | 0.268 | 0.093 | 0.298 | 1.0 | 0.392 | 0.251 | 0.0 | 0.504 | 30.066 | 30.71 |
| nei_matched_hard | 535.0 | 0.512 | 0.456 | 0.467 | 0.148 | 0.522 | 1.0 | 0.44 | 0.292 | 0.0 | 0.501 | 29.768 | 30.71 |
| annot_padded | 535.0 | 0.703 | 0.35 | 0.997 | 0.981 | 1.0 | 0.709 | 0.128 | 0.094 | 0.888 | 0.314 | 68.631 | 81.124 |