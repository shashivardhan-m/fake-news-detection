# EVALUATION_METHODOLOGY.md - Defensible Evaluation Design

## 1. Evaluation Strategies
### 1.1 Stratified Random Split (BASELINE)

**Description**: Standard 80/20 stratified train/test split, preserving label distribution but allowing publisher overlap between train and test.

**Code**: `train.py` lines 283-285:
### 1.3 Leave-One-Publisher-Out (LOPO) Evaluation

**Description**: Specific form of group-based split where each unique publisher is held out exactly one time. This is the most rigorous group-based evaluation when there are a moderate number of publishers.

**Implementation**: `publisher_held_out.py` `run_publisher_held_out_experiment()` function.
### 1.4 Temporal Split (If Reliable Dates Exist)

**Description**: Split based on publication date, where earlier articles go to training and later articles go to test. This measures generalization under temporal shift.

**Requirements**: Reliable publication dates must exist in the dataset
### 1.5 Independent External Evaluation

**Description**: Evaluation on a completely independent external benchmark dataset that was not involved in any way in model training or hyperparameter tuning.

**External Benchmark**: `data/external_benchmark.csv` (36 articles, 6 publishers × 3 Real/+ 3 Fake each)
### 1.6 Saturation Diagnostic (Exploratory)

**Description**: Evaluation on satirical articles to test whether models mistake satire for real news. This is an out-of-scope diagnostic, not a measure of factual misinformation detection.
## 2. Pipeline Requirements (Critical)

### 2.1 Preprocessing Must Fit Only on Training Data

All preprocessing (tokenizer fitting, TF-IDF fitting, publisher artifact stripping) must occur AFTER the train/test split. The current `train.py` has leakage issues where vectorizers/tokenizers are fitted on the entire dataset.
### 2.2 Group-Aware Splitting Implementation

When running LOPO or group-based experiments, ensure:

```python
### 2.3 No Test-Set-Driven Decisions

Prohibited practices that invalidate evaluation:
- Tuning hyperparameters on test set
### 2.4 Metrics and Confidence Intervals

**Primary Metrics**:
- Accuracy (overall correct classification rate)
- Macro F1 (unweighted mean of per-class F1, handles imbalance)
### 2.5 Confusion Matrix and Per-Class Analysis

Always report confusion matrix with:
- True Negatives (TN): Real correctly classified as Real
## 3. Evaluation Report Structure

Each experiment should report:

### 3.1 Experiment Configuration
## 4. Commands to Run Evaluations

### 4.1 Run Stratified Random Split Evaluation

```bash
python src/train.py --seed 42 --cv --train-lstm --train-transformer --epochs 5
```

This runs:
- 80/20 stratified random split (baseline)
- 5-fold cross-validation on training data
- Classical ML models (LR, RF, SVM, GB)
- Deep learning models (LSTM, Transformer) if requested
- External benchmark evaluation (if models trained first)
- Saves results to `models/results.json`
```

### 4.2 Run LOPO (Leave-One-Publisher-Out) Evaluation

```bash
python src/publisher_held_out.py --dataset data/external_benchmark.csv
```

This runs:
- LOPO cross-validation on external benchmark
- Per-publisher held-out results
- Comparison against random split baseline
- Saves report to `models/publisher_held_out_report.json`
```

### 4.3 Run External Benchmark Evaluation

```bash
python src/external_eval.py --benchmark data/external_benchmark.csv --satire-benchmark data/satire_benchmark.csv
```

This runs:
- Evaluation of trained models on independent external benchmark
- Wilson score confidence intervals for accuracy
- Bootstrap CIs for Macro F1
- Per-publisher breakdown
- Saturation diagnostic on satire examples
- Saves results to `models/external_eval_results.json`
```

### 4.4 Run Leakage Analysis

```bash
python src/leakage_experiments.py
```

This runs:
- Publisher cue & artifact frequency analysis
- Single-cue "reuters" heuristic evaluation
- Ablation study: cue-trained vs debiased model
- Saves report to `models/leakage_report.json`
```

### 4.5 Run Dataset Audit

```bash
python src/dataset_audit.py --dataset data/sample_isot.csv
```

This runs:
- Exact Reuters cue frequency audit
- Duplicate and near-duplicate contamination audit
- Saves report to `models/dataset_audit_report.json`
```
- Random seed used
- Dataset version/identifier
- Train/test split ratio
- Preprocessing settings (strip_cues, preserve_negation, etc.)
- Vectorizer/tokenizer fitting strategy
- Model type and parameters

### 3.2 Results by Split Type
- **Stratified Random Split**: Mean accuracy, macro F1, with CI
- **LOPO-CV**: Per-publisher results, overall mean, generalization gap
- **External Benchmark**: Accuracy with Wilson CI, per-publisher breakdown, accuracy drop
- **Temporal Split** (if applicable): Accuracy, comparison to random split

### 3.3 Leakage Analysis
- Publisher cue frequency in train vs test
- Duplicate/near-duplicate count across splits
- Vectorizer vocabulary overlap between train and test

### 3.4 Comparison Summary
- Random-split performance (upper bound, but inflated by leakage)
- Publisher-held-out performance (lower but more realistic)
- External benchmark performance (independent generalization)
- Generalization gap analysis (random - held-out, held-out - external)

### 3.5 Limitations
- Acknowledge split type limitations
- Report any remaining leakage
- Note dataset constraints (small sample size, publisher coverage)
- Saturation diagnostic sample size caveats
```
- False Positives (FP): Real misclassified as Fake
- False Negatives (FN): Fake misclassified as Real
- True Positives (TP): Fake correctly classified as Fake

Per-class metrics:
- Real class: Precision = TN / (TN + FP), Recall = TN / (TN + FN)
- Fake class: Precision = TP / (TP + FN), Recall = TP / (TP + FN)
```
- Weighted F1 (weighted by class support)
- Per-class precision, recall, F1-score

**Uncertainty Quantification**:
- **Wilson score interval** for accuracy (binomial proportion, robust for small samples)
- **Bootstrap confidence intervals** for Macro F1 (non-parametric, 1000 resamples)
- **Per-publisher Wilson intervals** for external benchmark

**Reporting Format**:
- Mean ± CI (e.g., 75.0% [58.9%, 86.2%])
- Report sample size with each metric
- Distinguish between point estimate and confidence interval
```
- Selecting threshold on test set
- Feature selection using test set statistics
- Model selection based on test set performance

All model selection and hyperparameter tuning must use cross-validation on training data only.
```
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.model_selection import GroupKFold

logo = LeaveOneGroupOut()
for train_idx, test_idx in logo.split(texts, labels, groups=publishers):
    # Ensures zero publisher overlap between train and test
    train_pubs = set(publishers[train_idx])
    test_pubs = set(publishers[test_idx])
    assert len(train_pubs.intersection(test_pubs)) == 0, "Publisher leakage detected!"
```
```

**Correct Pipeline Order**:
1. Load dataset
2. Split FIRST (before any preprocessing)
3. Fit preprocessing on training data only
4. Transform both train and test using fitted preprocessing
5. Train models on training features
6. Evaluate on test features

**Current Issues in `train.py`**:
- `FeatureExtractor.fit_transform()` called on all training texts after split (OK if split first)
- But `clean_and_deduplicate_dataset()` fits TF-IDF on ALL data before split (LEAKAGE)
- `SimpleTokenizer.fit_on_texts()` called on all texts before split (LEAKAGE)

**Required Fixes**:
- Move deduplication to after the split, or remove it from the main pipeline
- Fit `FeatureExtractor` only on `X_train` texts
- Fit `SimpleTokenizer` only on training texts
- Save fitted transformers for reproducibility
```

**Satirical Benchmark**: `data/satire_benchmark.csv` (N=4): The Onion, Babylon Bee, The Daily Mash

**Process**:
1. Evaluate trained models on satire benchmark
2. Report percentage classified as Real vs Fake
3. Document as exploratory diagnostic only

**Important**: Satire is treated as out-of-scope. The diagnostic reveals model limitations, not model failures in the fake news detection task.

**Metrics**: Per-model classification counts (Real vs Fake), per-model sample size

**Reporting**: 
- Sample size explicitly reported (N=4)
- No statistical claims beyond "exploratory diagnostic"
- Does not count toward primary benchmark performance
```

**Key Design Features**:
- Balanced within each publisher family (3 Real + 3 Fake)
- Temporal separation from ISOT (2022-2023 vs 2016-2017)
- Dateline stripping applied prior to feature extraction
- Verified labels with evidence-based ground truth
- Zero ISOT overlap (confirmed via MD5 hash and TF-IDF similarity)

**Process**:
1. Train models on ISOT (with proper fixes: tokenizer fitted on train only)
2. Load trained models and vectorizers
3. Apply ONLY test-time transformation (no re-fitting) to external benchmark
4. Evaluate using `external_eval.py` `run_full_external_evaluation()`

**Metrics**:
- In-domain accuracy (ISOT test set)
- External benchmark accuracy with Wilson 95% confidence intervals
- External Macro F1 with bootstrap confidence intervals
- Per-publisher breakdown
- Accuracy drop (Δ = in-domain - external)
- Macro F1 drop (Δ = in-domain - external)

**Critical Safeguards**:
- No hyperparameter tuning on external benchmark
- No threshold tuning on external benchmark (use default 0.5)
- Vectorizer/tokenizer fitted ONLY on training data, then frozen for external evaluation
- Preprocessing (cue stripping) consistent with training pipeline
```

**ISOT Dataset**: Dates are from 2017 (all articles), so temporal split is not meaningful for ISOT

**External Benchmark**: Dates from 2022-2023, separated from ISOT's 2016-2017 window

**Process**:
1. Sort articles by publication date
2. Use earlier % as training, later % as testing
3. Ensure no overlap in publication time period

**Metrics**: Same as stratified random split, plus temporal generalization analysis

**Risks**: 
- ISOT has no date variability (all 2017)
- Requires reliable, verified publication dates
- May still have publisher confounding within time periods
```

**Process**:
1. For each unique publisher in the dataset:
   - Hold out all articles from that publisher
   - Train on remaining publishers
   - Test on held-out publisher's articles
   - Verify no leakage: `assert held_out_pub not in training set`

2. Report per-publisher results and overall aggregate

**Per-Held-Out Publisher Metrics**:
- held_out_accuracy
- held_out_macro_f1
- test_sample_size
- real_count, fake_count in held-out set

**Overall Aggregate Metrics**:
- overall_held_out_acc = mean of per-fold accuracies
- overall_held_out_f1 = mean of per-fold macro F1s
- generalization_penalty = avg_random_acc - overall_held_out_acc

**Risks**: 
- With many publishers, some may have very few articles, making held-out evaluation noisy
- If a publisher has only 1-2 articles, the evaluation may not be representative
```
```python
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=args.seed, stratify=df['label']
)
```

**Risks**: 
- Publisher leakage (Reuters articles appear in both train and test)
- Tokenizer/vectorizer leakage if fitted before split
- Duplicate/syndicated articles in both splits

**Metrics Reported**: Accuracy, Precision, Recall, Macro F1, Weighted F1, ROC-AUC, PR-AUC, ECE, Confusion Matrix

**Per-Class Metrics**: Per-class precision, recall, F1-score

---
### 1.2 Group-Based Publisher Split

**Description**: Split where each group (publisher) appears exclusively in either train or test, but not both. This measures cross-publisher generalization with zero overlap.

**Implementation**: `publisher_held_out.py` uses `LeaveOneGroupOut()` (LOGO) cross-validation.

**Code**: `publisher_held_out.py` lines 71-72:
```python
logo = LeaveOneGroupOut()
```

**Per-Fold Evaluation**: For each held-out publisher:
- Train strictly on remaining publishers
- Evaluate exclusively on held-out publisher's articles
- Verify zero training representation: `assert held_out_pub not in train_pubs`

**Metrics per Publisher**: Accuracy, Macro F1, per-publisher confusion matrix

**Aggregate Metrics**: Mean accuracy across all held-out publishers, generalization gap (Δ = random CV accuracy - LOPO accuracy)

**Risks**: 
- Limited sample size per held-out publisher (may have few articles)
- Some publishers may be dropped if they have too few articles (minimum articles per publisher configurable)
```

This section describes multiple evaluation strategies that prevent data leakage and provide honest assessments of model generalization. Each strategy addresses specific leakage risks identified in the audit (AUDIT_REPORT.md).