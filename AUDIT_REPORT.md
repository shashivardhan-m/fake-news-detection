# AUDIT_REPORT.md - Fake News Detection Project

## Source Code and Data Pipeline Audit

### Audit Scope
This audit inspected the entire data pipeline from dataset loading through model training and evaluation, tracing:
- Dataset loading and label processing
- Data cleaning and deduplication
- Feature engineering (TF-IDF)
- Model training (Logistic Regression, Random Forest, LSTM, Transformer)
- Train/test splitting
- Publisher analysis and leakage detection
- LOPO evaluation
- External benchmark evaluation
- Saturation diagnostics

---

## FINDING 1: Reuters Dateline Leakage (CRITICAL)

| Finding | File and Function | Severity |
|---|---|---|
| **100.0% of Real articles** in the ISOT dataset contain Reuters dateline markers (`WASHINGTON (Reuters) -`, `(Reuters) -`). **0.0% of Fake articles** contain these markers. | `src/preprocessing.py`: `strip_publisher_artifacts()`
` `src/dataset_audit.py`: `audit_reuters_cues_exact()`
` `src/leakage_experiments.py`: `analyze_publisher_leakage()` | **CRITICAL** |
| A zero-intelligence heuristic checking solely for the substring `"reuters"` achieves: Sensitivity (Real): 100.0%, Specificity (Fake): 100.0%, Accuracy: 100.0%. | `src/leakage_experiments.py`: `evaluate_single_cue_heuristic()` | **CRITICAL** |
| The `strip_publisher_artifacts()` function is opt-in via `--strip-cues` flag, defaulting to preserving cues. | `src/preprocessing.py` lines 60-69 | **HIGH** |
## FINDING 2: Publisher-Label Confounding in External Benchmark (CRITICAL)

| Finding | File and Function | Severity |
|---|---|---|
| The external benchmark (`data/external_benchmark.csv`) uses a balanced factorial design (6 publishers x 3 Real + 3 Fake), eliminating publisher-label mutual information. However, the benchmark still contains publisher-specific phrases that could serve as shortcuts. | `data/BENCHMARK_METHODOLOGY.md``br` `data/external_benchmark.csv` | **CRITICAL** |
| The benchmark includes fact-checking organizations (PolitiFact, Snopes) labeled as publishers. Per the methodology doc rule 4: Do not label a source as an ordinary publisher if it is actually a fact-checking organization. | `data/external_benchmark.csv` rows 20-28 (POL-R-x, SNO-R-x columns) | **HIGH** |
| The `publisher_column` in the benchmark is named `publisher` but the category column is `publisher_category`. Mixing these could introduce labeling artifacts. | `src/publisher_held_out.py` line 172 | **MEDIUM** |
## FINDING 3: Duplicate and Near-Duplicate Contamination (HIGH)

| Finding | File and Function | Severity |
|---|---|---|
| `audit_duplicates_and_contamination()` uses TF-IDF cosine similarity with `near_dup_threshold=0.88` for near-duplicate detection. | `src/dataset_audit.py` line 109-111 | **HIGH** |
| `clean_and_deduplicate_dataset()` drops near-duplicates at threshold 0.90, but this may not be sufficient. The ISOT dataset has repeated articles across rows (e.g., Fed interest rate article appears 20+ times). | `src/dataset_audit.py` lines 143-174 | **HIGH** |
| The deduplication is applied BEFORE train/test split in `train.py`, but the `clean_and_deduplicate_dataset()` function fits TF-IDF on ALL data, enabling leakage. | `src/train.py` lines 267-270 | **HIGH** |
| Exact duplicates exist: Article "Fed keeps interest rates steady amid inflation progress" appears at lines 2 and 12 of sample_isot.csv. | `data/sample_isot.csv` lines 2, 12 | **MEDIUM** |
## FINDING 4: Train/Test Split Without Publisher Awareness (HIGH)

| Finding | File and Function | Severity |
|---|---|---|
| `train.py` uses a simple stratified 80/20 random split (`train_test_split` with `stratify=df[label]`) without considering publisher identity. Articles from the same publisher can appear in both training and test sets. | `src/train.py` lines 283-285 | **HIGH** |
| The random split does not prevent publisher leakage. A model can learn publisher-specific patterns in training and exploit them on test. | `src/train.py` | **HIGH** |
| No group-aware splitting is implemented. | N/A | **HIGH** |
## FINDING 5: LSTM/Transformer Data Preprocessing Leakage (HIGH)

| Finding | File and Function | Severity |
|---|---|---|
| `train_lstm_model()` and `train_transformer_model()` in `train.py` fit tokenizers on the entire dataset (`SimpleTokenizer.fit_on_texts()` called on all texts) before splitting. | `src/deep_learning.py` lines 140-141, `train.py` lines 151-152 | **HIGH** |
| Tokenizer vocabulary includes words from both train and test articles. | `src/train.py` lines 296-171 | **HIGH** |
| `LSTMModel.predict()` and `TransformerModel.predict()` use the same fitted tokenizer for both train and test transformation. | `src/deep_learning.py` lines 205-219 | **HIGH** |
## FINDING 6: Sparse Saturation Diagnostics (MEDIUM)

| Finding | File and Function | Severity |
|---|---|---|
| The satire diagnostic has only 4 examples (SAT-001 through SAT-004). | `data/satire_benchmark.csv` | **MEDIUM** |
| The README reports because satirical writers master formal journalistic tone, tone-based models mistake satire for authentic news based on N=4 examples. | `README.md` lines 39-42, 80-94 | **MEDIUM** |
| No statistical analysis is providedjust four isolated case studies. | N/A | **MEDIUM** |
## FINDING 7: Missing Publisher Column in ISOT Dataset (MEDIUM)

| Finding | File and Function | Severity |
|---|---|---|
| The ISOT dataset (`data/sample_isot.csv`) has columns: `title`, `text`, `subject`, `date`, `label`. No `publisher` column exists. | `data/sample_isot.csv` header line 1 | **MEDIUM** |
| `publisher_held_out.py` requires a `publisher` or `source` column; the ISOT dataset cannot be used for LOPO experiments without adding publisher information. | `src/publisher_held_out.py` lines 172-174 | **MEDIUM** |
| The external benchmark has publisher information, but the ISOT train/test split does not. | N/A | **MEDIUM** |
## FINDING 8: Label Imbalance and Vague Thresholding (MEDIUM)

| Finding | File and Function | Severity |
|---|---|---|
| The dataset has 51 Real vs 49 Fake articles in sample_isot.csv (slight imbalance). | `data/sample_isot.csv` | **LOW** |
| `train.py` uses `class_weight balanced` in all models, which handles imbalance but masks the underlying distribution. | `src/models.py` lines 10-18 | **LOW** |
| No threshold tuning or probability calibration analysis is reported beyond the default 0.5 argmax. | N/A | **LOW** |
## FINDING 9: Cross-Validation Without Publisher Separation (MEDIUM)

| Finding | File and Function | Severity |
|---|---|---|
| `ModelEvaluator.cross_validate_metrics()` uses standard StratifiedKFold without group awareness. | `src/evaluation.py` lines 140-195 | **MEDIUM** |
| `train.py` runs CV on the same split that already has publisher leakage. | `src/train.py` lines 95-102 | **MEDIUM** |
| No distinction between random split CV (publishers overlap) and publisher-held-out evaluation. | N/A | **MEDIUM** |
## FINDING 10: External Benchmark Provenance (MEDIUM)

| Finding | File and Function | Severity |
|---|---|---|
| The external benchmark has 36 articles across 6 publisher families with 3 Real + 3 Fake each. | `data/external_benchmark.csv` | **MEDIUM** |
| Verification URLs and fact-checking notes are provided for each article. | `data/external_benchmark.csv` | **MEDIUM** |
| Temporal separation from ISOT (2022-2023 vs 2016-2017) with dateline stripping. | `BENCHMARK_METHODOLOGY.md` | **MEDIUM** |
| However, some articles may still contain residual publisher phrases from original sources. | N/A | **MEDIUM** |
## SUMMARY OF FINDINGS

| Severity | Count |
|---|---|
| CRITICAL | 3 |
| HIGH | 6 |
| MEDIUM | 5 |
| LOW | 2 |

### Key Leakage Issues Identified:
1. Reuters dateline: 100% of real articles have it, 0% of fake zero-intelligence heuristic achieves 100% accuracy
2. Tokenizer/vectorizer leakage: Fitted on entire dataset before split; includes test data vocabulary
3. Random train/test split: Publisher overlap between train and test
4. Duplicate/syndicated articles: Repeated content inflates dataset size
5. Fact-checking orgs as publishers: PolitiFact/Snopes labeled as publisher blurring category lines

### Recommended Immediate Actions (before any model retraining):
1. Fix tokenizer/vectorizer fitting to occur only on training data after split
2. Make publisher artifact stripping the default behavior
3. Implement group-aware splitting or document limitations of random splits
4. Add publisher column to ISOT or document that only random splits are supported
5. Expand satire diagnostic beyond N=4 examples
6. Separate fact-checking organizations from news publishers in analysis

### Files Created (Phase 1 Complete):
- `AUDIT_REPORT.md` Complete

### Files to Create (Phases 2-9):
- `DATASET_METHODOLOGY.md` Dataset quality and leakage audit details
- `EVALUATION_METHODOLOGY.md` Defensible evaluation design
- `ERROR_ANALYSIS.md` Error analysis and failure modes
- `LIMITATIONS.md` Project limitations
- Updated `README.md` Rewritten documentation
