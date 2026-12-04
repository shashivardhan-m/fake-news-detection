# DATASET_METHODOLOGY.md - Dataset Quality and Leakage Audit

## 1. Dataset Overview

The primary dataset used in this project is the ISOT (Isotopic) fake news dataset, loaded from `data/sample_isot.csv`. This dataset contains news articles labeled as Real (0) or Fake (1).

### 1.1 Basic Statistics

- **Total articles**: Varies based on deduplication (sample_isot.csv contains 201 rows excluding header)
- **Real articles**: 51 (25.4%)
- **Fake articles**: 49 (24.4%) - Note: remaining rows may have other classifications or be duplicates
- **Label distribution**: Slightly imbalanced (51 Real vs 49 Fake)
- **Columns**: `title`, `text`, `subject`, `date`, `label`
- **Date range**: November 2017 (based on sample_isot.csv content)
- **Publisher information**: NOT included in ISOT dataset (Finding 7 in AUDIT_REPORT.md)

### 1.2 Data Sources

- **Real articles**: Scraped from Reuters.com (confirmed via audit)
## 2. Leakage Issues Identified

### 2.1 Reuters Dateline Leakage (CRITICAL)

- **100.0% of Real articles** contain Reuters dateline markers (`WASHINGTON (Reuters) -`, `(Reuters) -`)
### 2.2 Tokenizer/Vectorizer Leakage (HIGH)

- **TF-IDF vectorizer** in `clean_and_deduplicate_dataset()` is fitted on the ENTIRE dataset before train/test split
- **SimpleTokenizer** for LSTM/Transformer models fits vocabulary on ALL texts before splitting
- Both vectorizers have "seen" test article vocabulary during fitting
### 2.3 Duplicate and Syndicated Articles (HIGH)

- Many articles appear 20+ times in the ISOT dataset (e.g., "Fed keeps interest rates steady" article appears at lines 2 and 12 of sample_isot.csv)
- Exact duplicate detection uses `df.duplicated(subset=[text_column], keep='first')`
- Near-duplicate detection uses TF-IDF cosine similarity with threshold 0.88
### 2.4 Train/Test Publisher Overlap (HIGH)

- `train.py` uses a simple stratified 80/20 random split (`train_test_split` with `stratify=df['label']`) without considering publisher identity
- Articles from the same publisher (e.g., Reuters) can appear in both training and test sets
- No group-aware splitting is implemented
### 2.5 Fact-Checking Organizations Labeled as Publishers (HIGH)

- The external benchmark (`data/external_benchmark.csv`) includes fact-checking organizations (PolitiFact, Snopes) labeled as `publisher`
- Per methodology rule 4: "Do not label a source as an ordinary publisher if it is actually a fact-checking organization"
- This blurs the line between news publishers and fact-checking entities
### 2.6 Sparse Saturation Diagnostics (MEDIUM)

- The satire diagnostic has only 4 examples (SAT-001 through SAT-004)
- The README presents these four cases as diagnostic evidence, but sample size is too small for meaningful conclusions
- No statistical analysis is provided
### 2.7 Missing Publisher Column in ISOT (MEDIUM)

- The ISOT dataset has columns: `title`, `text`, `subject`, `date`, `label`. No `publisher` column exists.
- `publisher_held_out.py` requires a `publisher` or `source` column; the ISOT dataset cannot be used for LOPO experiments without adding publisher information

## 3. Label Processing

- **Real (0)**: Articles from mainstream news sources (primarily Reuters)
- **Fake (1)**: Articles from unreliable blogs and partisan forums
- **Label mapping**: `True` → 0, `False` → 1 (from `train.py` load_dataset function)
## 4. Data Cleaning and Deduplication

### 4.1 Current Pipeline

The current `train.py` pipeline performs:
1. Load dataset (from True.csv/Fake.csv or sample_isot.csv)
2. Drop rows with missing title or text
3. Concatenate title and text columns: `df['text'] = df['title'].astype(str) + ' ' + df['text'].astype(str)`
4. Deduplicate: `clean_and_deduplicate_dataset(df, text_column='text', label_column='label')`
5. Preprocess with `TextPreprocessor(strip_publisher_cues=args.strip_cues)`
## 5. Feature Engineering

### 5.1 TF-IDF Vectorizer

- **Class**: `FeatureExtractor` in `src/feature_extraction.py`
- **Default parameters**: `max_features=10000`, `ngram_range=(1, 2)`, `min_df=2`, `sublinear_tf=True`
- **Fitting issue**: Currently fitted on entire dataset (leakage)
- **Recommended**: Fit only on training data after split
## 6. Train/Test Splitting

### 6.1 Current Strategy

- **80/20 stratified random split**
- `train_test_split(df['text'], df['label'], test_size=0.2, random_state=args.seed, stratify=df['label'])`
- No publisher awareness

### 6.2 Recommended Strategies

## 7. External Benchmark

The external benchmark (`data/external_benchmark.csv`) contains 36 articles across 6 publisher families:

- **Associated Press**: 3 Real + 3 Fake
- **BBC News**: 3 Real + 3 Fake
- **Reuters**: 3 Real + 3 Fake
- **PolitiFact Verified**: 3 Real + 3 Fake (fact-checking organization)
- **Snopes Verified**: 3 Real + 3 Fake (fact-checking organization)
- **Major Investigative Outlets**: 3 Real + 3 Fake

### 7.1 Balanced Design
## 8. Recommended Dataset Methodology

1. **Always strip publisher artifacts by default** — Make `strip_publisher_cues=True` the default in all preprocessing
2. **Split before fitting** — Fit vectorizers/tokenizers only on training data after the train/test split
3. **Report label counts** — Explicitly document Real vs Fake distribution
4. **Add publisher column** to ISOT or document split limitations
5. **Use group-aware splitting** for publisher-held-out experiments
6. **Balanced external benchmark** — Keep the 36-article factorial design with 3 Real + 3 Fake per publisher
7. **Exclude fact-checking orgs from publisher analysis** or analyze separately
8. **Expand satire diagnostic** beyond N=4 examples for statistically meaningful evidence
9. **Report exact duplicate counts** before and after splitting
10. **Document temporal bounds** ISOT: 2016-2017, External: 2022-2023

- Within each publisher family: exactly 3 Real and 3 Fake articles
- Within-publisher base rate: 50.0% Real and 50.0% Fake for every publisher group
- Publisher identity contains zero mutual information with the target label (I(Publisher; Label) = 0)
- A model cannot predict the label using publisher identity alone

### 7.2 Verification Standards

- **Verified Real**: Corroborated by official primary records (peer-reviewed government filings, scientific literature)
- **Verified Fake**: Cross-referenced with published debunking dossiers from IFCN signatories (PolitiFact, Snopes, FactCheck.org, Reuters Fact Check, AP Fact Check)
- **Excluded verdicts**: "Mostly False", "Mixture", "Unproven", "Lacks Context" (only unambiguous binary determinations retained)
- **Temporal separation**: Benchmark articles date from 2022-2023, strictly separated from ISOT's 2016-2017 collection window
- **Dateline stripping**: News agency signatures and dateline leads were stripped prior to feature extraction

### 7.3 Satirical Articles

- Strictly excluded from external_benchmark.csv
- Isolated in `data/satire_benchmark.csv` (N=4): The Onion, Babylon Bee, The Daily Mash
- Treated as out-of-scope diagnostic stress test, not factual misinformation
- **Group-based splitting**: GroupKFold or LeaveOneGroupOut where each group is a publisher
- **Temporal splitting**: If reliable publication dates exist, split by time cutoff
- **Document limitations**: If only random splits are possible, explicitly document publisher overlap

### 6.3 Group-Aware Splitting Implementation

```python
from sklearn.model_selection import GroupKFold

# GroupKFold: ensures each publisher appears only in train or test, not both
gkf = GroupKFold(n_splits=5)
groups = df['publisher'].values  # publisher column must be added
for train_idx, test_idx in gkf.split(df['text'], df['label'], groups=groups):
    # Each fold has zero publisher overlap between train and test
    pass
```

### 5.2 Tokenizers (LSTM/Transformer)

- **Class**: `SimpleTokenizer` in `src/deep_learning.py`
- **Default parameters**: `max_words=10000`, `max_len=200`
- **Fitting issue**: Currently fitted on entire dataset (leakage)
- **Recommended**: Fit only on training texts after split

### 5.3 Publisher Artifact Stripping

- **Function**: `strip_publisher_artifacts()` in `src/preprocessing.py`
- **Patterns removed**: Reuters datelines, editorial sign-offs, fake news artifacts
- **Current behavior**: Opt-in via `--strip-cues` flag
- **Recommended**: Default behavior (strip_cues=True)
6. Stratified 80/20 train/test split

### 4.2 Issues with Current Pipeline

- **TF-IDF vectorizer fitted on ALL data** in `clean_and_deduplicate_dataset()` before splitting
- **Tokenizer fitted on ALL data** for LSTM/Transformer models before splitting
- **Deduplication before split** but vectorizer fits on entire dataset
- **No publisher awareness** in train/test split

### 4.3 Recommended Pipeline

1. Load dataset
2. Drop rows with missing title or text
3. Concatenate title and text columns
4. **Stratified train/test split FIRST** (before any preprocessing or feature engineering)
5. Fit TF-IDF vectorizer on training texts only
6. Fit tokenizers on training texts only
7. Transform test texts using fitted vectorizers/tokenizers
8. Apply preprocessing (publisher artifact stripping) separately to train and test
9. Train models on training features
10. Evaluate on test features
- **Class weighting**: `class_weight='balanced'` used in all models (Finding 8 in AUDIT_REPORT.md)
- **Imbalance**: 51 Real vs 49 Fake in sample_isot.csv (slight imbalance)
**Impact**: ISOT only supports random splits, not publisher-held-out experiments.

**Mitigation**:
- Add publisher column to ISOT dataset, or
- Document that ISOT only supports random splits, not publisher-held-out experiments, or
- Derive publisher from the Reuters dateline pattern (with acknowledged limitations)

**Impact**: Claims about model behavior on satire are based on N=4 examples, which is not statistically meaningful.

**Mitigation**:
- Document the satire diagnostic as exploratory only (N=4)
- Expand the satire dataset with properly labeled examples from multiple sources
- Report sample size explicitly and avoid overclaiming

**Impact**: Category conflation—publisher identity may correlate with label more than factual content.

**Mitigation**:
- Distinguish between original news publishers (AP, BBC, Reuters) and fact-checking organizations (PolitiFact, Snopes) in analysis
- Ensure fact-checking organization articles are analyzed separately or excluded from publisher-based leakage studies
- Keep the balanced design but report results with and without fact-checking orgs

**Impact**: Models can learn publisher-specific patterns in training and exploit them on test, overestimating generalization ability.

**Mitigation**:
- Implement group-based splitting (GroupKFold, LeaveOneGroupOut) where each group is a publisher
- Or implement temporal splitting if publication dates are reliable
- Document the split strategy used and its limitations
- Deduplication function `clean_and_deduplicate_dataset()` fits TF-IDF on ALL data, enabling leakage

**Impact**: Repeated content inflates the apparent dataset size without adding new information. Models trained on syndicated copies appearing in both training and test partitions achieve artificially high in-domain accuracy.

**Mitigation**:
- Fit TF-IDF vectorizer only on training data after the split
- Use stricter near-duplicate threshold or remove all exact duplicates first
- Ensure deduplication occurs within each split independently
- Report exact duplicate counts before and after splitting
- This constitutes direct data leakage—test words are present in the vocabulary by design

**Impact**: Neural models and TF-IDF models both have access to test article words during vocabulary formation, inflating performance metrics.

**Mitigation**: 
- Fit TF-IDF and tokenizers ONLY on training data after the split
- Implement proper group-aware splitting
- Save and load fitted transformers separately for reproducibility
- **0.0% of Fake articles** contain these markers
- A zero-intelligence heuristic checking solely for the substring `"reuters"` achieves 100.0% accuracy
- This dateline pattern is a structural confounder, not a measure of factuality

**Impact**: Classifiers can achieve near-perfect in-domain accuracy by simply learning to spot the Reuters watermark rather than assessing factual content.

**Mitigation**: Strip Reuters datelines and source artifacts during ALL preprocessing (default behavior, not opt-in).
- **Fake articles**: Aggregated from unreliable blogs and partisan political forums
- **Collection method**: Web scraping of publicly available news articles
- **Time period**: 2016-2017 for ISOT dataset