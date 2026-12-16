# Code and data audit — 2026-12-16

Scope: all source, tests, data schemas, application and documentation at base commit `749ddb2f12b2aa9b7857abc3a5d4eaff3cb84288`. Reviewed statically and exercised the classical workflow using the bundled data. Historical audit findings and results remain accessible at that commit; the revised results are not directly comparable because the preprocessing and evaluation protocol changed.

## Findings and remediation

| Severity | Finding | Remediation/status |
|---|---|---|
| Critical | The fixture has 200 rows but 180 duplicate bodies. Only 20 distinct bodies, 10 per class; the old 100% score was not reproducible on this defensible split. | Deduplicate normalized text before splitting; retain sample counts and overlap report. **Data weakness remains.** |
| Critical | External source URLs and assertions do not demonstrate that the supplied text is original or that the label is independently verified. The CSV contains publication dates beyond the previously claimed 2022–2023 window; some entries group debunked claims by a fact-checking/reference source rather than original publisher. | Relabel as exploratory; preserve original records. Manual provenance and licensing review still required. |
| High | Main classical CV fit a vectorizer on the entire outer training set before CV; the evaluator also refit the supplied model in place. | Fit fresh vectorizer/classifier pipelines per fold; clone estimators. |
| High | Deduplication used corpus-fitted TF-IDF and dense N×N similarities, and silently retained one label for contradictory identical texts. | Stateless hashed sparse block matching, normalized text, conflicting-pair quarantine; worst-case runtime still quadratic. |
| High | Neural training used raw text while inference and external evaluation used cleaned text; validation vocabulary was fitted before internal split. | Consistent cleaned input; fit vocabulary on neural training partition and seed initialization. |
| High | Transformer attention saw padding; BiLSTM final state included padded positions. | Attention padding mask and packed sequences. Static correction; neural runtime validation pending. |
| High | Training crashed in external evaluation after model fitting because caller expected two values but function returned three. | Corrected return handling and ran training/external commands successfully. |
| High | Stale model artifacts and mismatched cue flags could silently invalidate inference. | Versioned run metadata, active model list, mandatory matching preprocessing, incomplete-run guard. Retrain old artifacts. |
| Medium | NLTK automatically attempted downloads at import and silently varied behavior depending on installed corpora; contraction expansion mishandled suffix order, and TF-IDF discarded single digits. | Deterministic default stopword handling, optional explicitly requested NLTK transformations; corrected contraction order and token pattern. |
| Medium | Short/all-unknown inputs were still given a definitive prediction; empty attribution result was missing a key the UI accesses. | Abstain without requiring artifacts for short inputs; detect zero vocabulary overlap; stable explanation schema. |
| Medium | Linear SHAP used the same evaluated row as the background; newer SHAP output dimensionality was not handled. | Exact linear coefficient × feature values; handle tree output shape and avoid pretending a single SVM fold explains the final model. SHAP dependency unavailable for runtime verification. |
| Medium | ECE excluded probability zero; single-class confusion matrices could have wrong shape. | Include zero and fix binary label ordering; report Brier/ECE on valid probabilities. |
| Medium | LOPO reported means of uneven random folds vs pooled held-out metrics; record provenance and overlap not tracked. | Pooled predictions, group separation check, near-overlap guard, per-record outputs. |
| Medium | Report filenames/claims were inconsistent and the UI duplicated its own inference logic. | Shared inference path, clear demo labels, metadata/diagnostics, historical claims removed from current README. |
| Low | Tests depended on PyTorch even for classical tests. | Lazy optional imports, regression suite, proposed separate CI jobs. |

## Actual verification

- Source snapshot matched the Git blob hashes for every tracked file.
- Classical training, external evaluation, dataset audit, cue-ablation and LOPO commands executed.
- 14 new standard-library regression tests passed.
- Python syntax compilation passed for source, UI and tests.
- Full pytest execution, PyTorch neural execution, SHAP tree runtime and Streamlit UI were not verified in the audit environment because those optional dependencies were unavailable and package downloads were blocked. CI is provided to run the broader suite.

## Remaining priorities

1. Replace the demonstration fixture with a traceable, licensed research corpus. Verify source URLs, original claim text, exact verdicts and labels for every external example; distinguish claim source from verifying outlet.
2. Build a substantially larger development set and a locked, independently verified evaluation set. Group by original source and event/claim family. Deduplicate across all splits and check time-based generalization.
3. Use a separate development set for model/threshold selection and calibration. SVM calibration inside the training partition is not evidence of calibration on unseen publishers; validate externally.
4. Run repeated-seed experiments with paired model comparisons and uncertainty intervals suitable for correlated claims. Save exact splits and predictions.
5. Add a genuine pretrained transformer baseline only after dataset quality and split protocol are sound. Text-style classification is not fact verification; evaluate evidence-based retrieval separately.

No new article text, verification URLs or claimed ground-truth labels were fabricated during this remediation.
