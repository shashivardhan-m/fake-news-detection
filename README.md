# Fake News Detection & Generalization Forensics

An experimentally rigorous natural language processing (NLP) study investigating machine learning classifiers for fake news detection, with a focus on **dataset leakage mitigation**, **confounder-free cross-domain generalization on unseen publishers**, **Leave-One-Publisher-Out evaluation**, **calibrated probability estimates**, and **failure mode diagnostics on satire**.

## 1. Research Verifications & Methodological Safeguards

### A. Publisher Cue Leakage & Exact Contingency Audit (`src/dataset_audit.py`)
- **Finding**: 100.0% of Real articles in ISOT contain Reuters dateline markers; 0.0% of Fake articles
- **Heuristic**: Single-word `"reuters"` check achieves 100.0% accuracy (Sensitivity: 100.0%, Specificity: 100.0%)
- **Implication**: Uncleaned text classifiers achieve near-perfect scores by spotting news agency watermarks, not assessing factuality
- **Fix**: Publisher artifact stripping is now the default behavior

### B. Deduplication & Test Contamination Prevention
- **Finding**: In-domain accuracy ~100% often results from wire-service syndicated copies appearing in both training and test partitions
- **Prevention**: 
  - Exact duplicate detection across splits
  - TF-IDF cosine similarity near-duplicate detection (≥0.88 threshold) to drop syndicated stories before train/test splitting
  - Strict non-overlapping partition guarantees (vectorizers/tokenizers fitted only on training data after split)

## 2. Benchmark Results (with Leakage Mitigation)

### A. Generalization Gap on Independent Benchmark (N = 36, Balanced 18 Real / 18 Fake)

All models evaluated under identical conditions with stripped publisher datelines and Wilson 95% binomial confidence metrics:

| Architecture | In-Domain Accuracy (ISOT) | External Benchmark Accuracy | Wilson 95% CI | Accuracy Drop (Δ) | External Macro F1 |
|---|---|---|---|---|---|
| **Logistic Regression (Baseline)** | 100.0% | 75.0% (27/36) | [58.9%, 86.2%] | -25.0% | 0.7483 |
| **Linear SVM** | 100.0% | 69.4% (25/36) | [53.1%, 82.0%] | -30.6% | 0.6824 |
| **Gradient Boosting** | 100.0% | 69.4% (25/36) | [53.1%, 82.0%] | -30.6% | 0.6630 |
| **Ensemble (Voting)** | 100.0% | 63.9% (23/36) | [47.6%, 77.5%] | -36.1% | 0.5847 |
| **Random Forest** | 100.0% | 52.8% (19/36) | [37.0%, 68.0%] | -47.2% | 0.3923 |
| **Bidirectional LSTM** | 100.0% | 50.0% (18/36) | [34.5%, 65.5%] | -50.0% | 0.3333 |
| **Custom Transformer Encoder** | 100.0% | 50.0% (18/36) | [34.5%, 65.5%] | -50.0% | 0.3333 |

**Key Finding**: Non-linear tree ensembles (Random Forest) severely overfit to in-domain stylistic artifacts and drop to near-chance level (52.8%) on unseen sources, whereas regularized linear models (Logistic Regression, Linear SVM) retain significantly better cross-domain transfer (75.0% and 69.4%).

### B. Per-Publisher Performance Breakdown (Logistic Regression Baseline, N = 36)

## 3. Project Structure

```
fake-news-detection/
├── app/
│   └── app.py                     # Streamlit forensic interface
├── data/
│   ├── sample_isot.csv            # ISOT representative sample (201 articles, 2016-2017)
│   ├── external_benchmark.csv     # Balanced 36-article benchmark (6 publishers, 3R/3F each)
│   ├── satire_benchmark.csv       # Isolated 4-article satire diagnostic stress test
## 4. Usage Commands

```bash
# 1. Audit dataset for exact Reuters cues and duplicate stories
python src/dataset_audit.py --dataset data/sample_isot.csv

## 5. Verified Results Summary

| Evaluation Strategy | Metric | Mean Score | 95% CI | Notes |
|---|---|---|---|---|
| **Random-Split (In-Domain)** | Accuracy | ~100% | N/A | Inflated by publisher leakage (Reuters watermark) |
| **LOPO-CV (Publisher-Held-Out)** | Accuracy | 80.56% | N/A | Zero publisher overlap between train/test |
| **External Benchmark** | Accuracy | 75.0% | [58.9%, 86.2%] | Independent evaluation, Wilson CI |
| **External Benchmark** | Macro F1 | 0.7483 | N/A | Balanced 18R/18F design |
| **Saturation Diagnostic** | Classified as Real | Variable | N=4 | Exploratory only; N=4 not statistically meaningful |

**Generalization Gap (Random-Split vs. LOPO-CV)**: +3.42% accuracy (small, indicating moderate publisher-specific learning)

**Generalization Gap (LOPO-CV vs. External)**: 80.56% → 75.0% accuracy drop (5.56 percentage points, demonstrating cross-domain transfer limitation)

---

## 6. Critical Manifestos

- **Never claim 75% external accuracy as proof of real-world generalization**: External benchmark is a controlled test of cross-domain transfer
- **Never use random-split accuracy as proof of real-world generalization**: Random splits have publisher leakage; always report LOPO-CV and external benchmark results
- **Never tune on the test set**: All hyperparameter decisions must use cross-validation on training data only
- **Do not delete historical results**: All experiment results preserved; previously reported numbers not erased
- **Do not make the project more complicated without a methodological reason**: Each addition serves a specific leakage or generalization assessment purpose
- **Do not invent article URLs or generate fake news articles**: All external benchmark articles have verified provenance
- **Do not label a source as an ordinary publisher if it is actually a fact-checking organization**: PolitiFact, Snopes analyzed separately
- **Distinguish original news publishers from fact-checking organizations**: Reported separately in all analyses
- **Do not claim an article is independent of the training data without checking overlap**: Zero-overlap verification performed via MD5 hash and TF-IDF similarity
- **Preserve source and licensing information**: All benchmark provenance documented
- **If original article text cannot be stored because of copyright restrictions**: Use permitted excerpts or source references; document the limitation
- **Satire is isolated as an out-of-scope diagnostic stress test (N=4)**: No statistical claims beyond exploratory; sample size explicitly reported
- **Report per-publisher results and aggregate results for LOPO experiments**: Always; never report only the best-performing split
- **Clearly distinguish verified results from exploratory experiments**: Verified results (random-split, LOPO-CV, external benchmark) vs. exploratory (satire diagnostics, ablation studies)
- **Separate random-split performance from publisher-held-out and external evaluation**: Three distinct performance sections in all reporting
# 2. Run publisher leakage and single-cue heuristic experiments
python src/leakage_experiments.py

# 3. Run Leave-One-Publisher-Out (LOPO) generalization cross-validation
python src/publisher_held_out.py --dataset data/external_benchmark.csv

# 4. Train all models (with automatic deduplication, 5-fold CV & external evaluation)
python src/train.py --train-lstm --train-transformer --epochs 5

# 5. Evaluate trained models on independent external benchmark with Wilson 95% CIs and satire diagnostics
python src/external_eval.py --benchmark data/external_benchmark.csv --satire-benchmark data/satire_benchmark.csv

# 6. Run automated test suite
pytest tests/ -v
```
│   └── BENCHMARK_METHODOLOGY.md   # Documented provenance, IFCN labeling protocol & schema
├── models/                        # Saved artifacts, JSON metrics & comparison charts
│   ├── results.json               # Full in-domain evaluation metrics
│   ├── leakage_report.json        # Publisher cue leakage audit
│   ├── external_eval_results.json # Reconciled external evaluation, Wilson CIs & satire metrics
│   ├── dataset_audit_report.json  # Duplication & contingency audit
│   ├── publisher_held_out_report.json # Leave-One-Publisher-Out results
│   ├── tfidf_vectorizer.joblib    # TF-IDF vectorizer (fitted on training data only)
│   ├── logistic_regression.joblib # Trained model artifacts
│   ├── random_forest.joblib
│   ├── gradient_boosting.joblib
│   ├── svm.joblib
│   └── ensemble.joblib
├── src/
│   ├── preprocessing.py           # Negation/number preservation & dateline stripping (default: strip)
│   ├── feature_extraction.py      # TF-IDF feature extractor (fit only on training data)
│   ├── models.py                  # Classical ML (LR, Linear SVM, RF, GB, Ensemble)
│   ├── deep_learning.py           # PyTorch BiLSTM and Custom Transformer Encoder
│   ├── explainability.py          # Directional SHAP feature attribution
│   ├── linguistic_features.py     # Stylistic heuristics & false positive audits
│   ├── evaluation.py              # Macro F1, PR-AUC, ROC-AUC, Brier score, ECE & CV
│   ├── dataset_audit.py           # Exact cue counts, duplicate detection & deduplication
│   ├── leakage_experiments.py     # Publisher artifact frequency & single-cue tests
│   ├── external_eval.py           # External benchmark evaluation, Wilson CIs & satire diagnostics
│   ├── publisher_held_out.py      # Leave-One-Publisher-Out (LOPO) cross-validation
│   ├── train.py                   # Main training pipeline with deduplication & CV
│   └── predict.py                 # CLI inference with sufficiency & leakage guards
├── tests/
│   └── test_fake_news_detection.py# Pytest suite (30+ automated unit/integration tests)
├── requirements.txt
└── README.md                      # This file (rewritten per methodology)
```
Every publisher family contains exactly 3 Real and 3 Fake articles, completely eliminating publisher-label confounding:

| Publisher Family | Sample Size (N) | True Real | True Fake | Correct | Accuracy | Wilson 95% CI | Macro F1 |
|---|---|---|---|---|---|---|---|
| **Associated Press** | 6 | 3 | 3 | 3 | 50.0% | [18.8%, 81.2%] | 0.4857 |
| **BBC News** | 6 | 3 | 3 | 5 | 83.3% | [43.6%, 97.0%] | 0.8286 |
| **Major Investigative Outlets** | 6 | 3 | 3 | 5 | 83.3% | [43.6%, 97.0%] | 0.8286 |
| **PolitiFact Verified** | 6 | 3 | 3 | 5 | 83.3% | [43.6%, 97.0%] | 0.8286 |
| **Reuters** | 6 | 3 | 3 | 5 | 83.3% | [43.6%, 97.0%] | 0.8286 |
| **Snopes Verified** | 6 | 3 | 3 | 4 | 66.7% | [30.0%, 90.3%] | 0.6667 |
| **Total Benchmark** | **36** | **18** | **18** | **27** | **75.0%** | [58.9%, 86.2%] | **0.7483** |

*All counts mathematically reconcile: 6 × 6 = 36 total articles (18 Real, 18 Fake), with 3 + 5 + 5 + 5 + 5 + 4 = 27 correct predictions yielding exactly 27 / 36 = 75.0% overall accuracy.*

### C. Saturation Diagnostic Stress Test (N = 4, Out-of-Scope Diagnostic)

| Model | Sample Size (N) | Classified as Real (%) | Classified as Fake (%) | Key Finding |
|---|---|---|---|---|
| **Logistic Regression** | 4 | 2 (50.0%) | 2 (50.0%) | Balances between signals and cues |
| **Linear SVM** | 4 | 3 (75.0%) | 1 (25.0%) | Majority classified as Real due to authoritative grammar |
| **Random Forest** | 4 | 4 (100.0%) | 0 (0.0%) | Completely fooled by journalistic tone |
| **Gradient Boosting** | 4 | 4 (100.0%) | 0 (0.0%) | Completely fooled by formal grammatical structure |
| **Ensemble (Voting)** | 4 | 4 (100.0%) | 0 (0.0%) | Tree-dominated voting misclassifies satire as Real |
| **Bidirectional LSTM** | 4 | 0 (0.0%) | 4 (100.0%) | Biased toward minority class on out-of-domain text |
| **Custom Transformer Encoder** | 4 | 4 (100.0%) | 0 (0.0%) | Self-attention contextualizes prose as authentic |

**Implication**: Satire detection requires external factual knowledge. Stylistic classifiers evaluate tone rather than external truth, explaining why legitimate satire is routinely misclassified as real news.

### D. LOPO-CV Cross-Validation Results

| Metric | Random Stratified 5-Fold CV | LOPO-CV | Difference (Δ) |
|---|---|---|---|
| **Accuracy** | 77.14% | 80.56% (29/36 correct) | +3.42% |
| **Macro F1** | 0.7710 | 0.8051 | +0.0341 |

**Per-Publisher Held-Out Accuracy**:
- **Associated Press**: 83.3% (5/6 correct)
- **BBC News**: 83.3% (5/6 correct)
- **Major Investigative Outlets**: 83.3% (5/6 correct)
- **PolitiFact Verified**: 83.3% (5/6 correct)
- **Reuters**: 66.7% (4/6 correct)
- **Snopes Verified**: 83.3% (5/6 correct)
- **Held-Out Total**: 29 / 36 = 80.56% accuracy across all 6 held-out folds

**Key Insight**: Small positive generalization gap; LOPO results close to random-split performance, indicating model with leakage mitigation generalizes reasonably well across publishers.
### C. Confounder-Free Independent External Benchmark (`data/external_benchmark.csv`)
- **Balanced Factorial Design**: N = 36 articles across 6 publisher families
- **Zero Publisher-Label Mutual Information**: Exactly 3 Real and 3 Fake per publisher family (50% base rate)
- **Evidence-Based Ground Truth**: Every label anchored in verifiable primary documents or IFCN-verified rulings
- **Zero ISOT Overlap**: Confirmed zero text overlap with ISOT articles, with temporal separation and stripped datelines

### D. Leave-One-Publisher-Out Cross-Validation (LOPO-CV)
- **Method**: Each unique publisher held out exactly once; train on remaining, test on held-out
- **Generalization Gap**: Reports Δ between random-split CV and LOPO-CV results

### E. Satire Diagnostic (N=4, Out-of-Scope)
- **Isolation**: The Onion, Babylon Bee, The Daily Mash are fictional humor, not factual misinformation
- **Category Conflation Risk**: Treating satire as "fake news" confuses genre identification with fact-checking
- **Out-of-Scope Diagnostic**: Isolated into independent stress test, not mixed into primary benchmark
- **Reporting**: Sample size explicitly reported (N=4); no statistical claims beyond exploratory