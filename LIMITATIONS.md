# LIMITATIONS.md - Project Limitations

## 1. Dataset Limitations

### 1.1 ISOT Dataset Is Not Representative of Real World
## 2. Methodological Limitations

### 2.1 Random-Split Inflation
- **Scope**: Standard 80/20 random split allows publisher overlap between train and test
- **Impact**: In-domain accuracy (~100%) is artificially inflated; does not measure real-world generalization
### 2.8 No Hyperparameter Optimization
- **Scope**: Models use fixed parameters; no grid search or random search
## 3. Evaluation Limitations

### 3.1 Small External Benchmark (N=36)
- **Scope**: Only 36 articles across 6 publisher families
- **Impact**: Limited statistical power; per-publisher results have wide confidence intervals
## 4. Model Limitations

### 4.1 Shallow Text Representations
- **Scope**: TF-IDF unigrams+bigrams; LSTM/Transformer with limited training (5 epochs)
- **Impact**: Models may not capture deep semantic relationships; performance ceiling
## 5. Reproducibility Limitations

### 5.1 Dependence on External Data Files
- **Scope**: Requires specific CSV files at fixed paths (`data/sample_isot.csv`, etc.)
- **Impact**: Without exact file paths and contents, results cannot be reproduced
## 6. External Validity Limitations

### 6.1 ISOT Does Not Represent Real-World Fake News
- **Scope**: ISOT's real articles from Reuters; fake articles from blogs/forums
- **Impact**: Model may learn source-specific patterns rather than general fake news features
## 7. Summary of Limitation Severity

| Severity | Count | Key Issues |
|---|---|---|
| CRITICAL | 3 | Random-split inflation, tokenizer/vectorizer leakage, external validity (ISOT ≠ real world) |
| HIGH | 5 | Opt-in cue stripping, fact-checking orgs as publishers, LOPO not integrated, satire N=4, fact-checking org labeling |
| MEDIUM | 7 | Small sample size, temporal stagnation, no temporal generalization, small external benchmark, no probability calibration, human evaluation, English-only |
| LOW | 4 | Fixed threshold, no hyperparameter optimization, Wilson CI width, seed configurability |
- **Severity**: CRITICAL - Limits real-world generalization claims
- **Fix**: Use external benchmark for generalization assessment; acknowledge ISOT limitations

### 6.2 English-Language Only
- **Scope**: All articles in English; no multilingual evaluation
- **Impact**: Results not applicable to other languages; language-specific features may dominate
- **Severity**: MEDIUM - Language limitation; document and report
- **Fix**: Not fixable without multilingual data; document limitation

### 6.3 No Human Evaluation
- **Scope**: No human annotation validation; model outputs not verified by human experts
- **Impact**: Model errors may differ from human judgment; automatic metrics may not align with human assessment
- **Severity**: MEDIUM - Acknowledge; future work could include human studies
- **Fix**: Include human evaluation in future work
- **Severity**: MEDIUM - File paths are documented; data structure is documented
- **Fix**: Document data provenance; include sample data if possible

### 5.2 Random Seed Configurability
- **Scope**: Seed is configurable but default is 42; no systematic seed sweep
- **Impact**: Results may vary with different seeds; no variability assessment
- **Severity**: LOW - Seed is documented and configurable
- **Fix**: Document seed; run multiple seeds in future work

### 5.3 Model Artifacts Not Saved Across Runs
- **Scope**: Models saved to `models/` directory; deleting models requires retraining
- **Impact**: Hard to regenerate predictions without retraining; violates "metrics regenerated from saved predictions" goal
- **Severity**: MEDIUM - Progress toward saving predictions; some metrics can be regenerated
- **Fix**: Save prediction results alongside models; enable metric regeneration
- **Severity**: MEDIUM - More training could improve performance; 5 epochs is minimal
- **Fix**: Train longer; use more epochs and model selection

### 4.2 No Ensemble of Architectures
- **Scope**: Single model type per category; no stacking or blending beyond voting ensemble
- **Impact**: Misses potential synergies between different model types
- **Severity**: LOW - Ensures fair comparison; not a fundamental limitation
- **Fix**: Could add more ensembling in future work

### 4.3 Fixed Classification Threshold
- **Scope**: All models use default 0.5 threshold on predicted probabilities
- **Impact**: May not be optimal for all models; precision-recall tradeoff not explored
- **Severity**: LOW - Threshold tuning is straightforward; not the study focus
- **Fix**: Evaluate across threshold range; report precision-recall curves

### 4.4 No Probability Calibration Analysis
- **Scope**: Predicted probabilities not assessed for calibration (except ECE)
- **Impact**: Probabilities may not reflect true likelihood; confidence estimates unreliable
- **Severity**: MEDIUM - Affects decision-making based on predicted probabilities
- **Fix**: Add calibration using CalibratedClassifierCV or Platt scaling; report ECE
- **Severity**: MEDIUM - Benchmark is balanced and well-designed but small
- **Fix**: Expand external benchmark with more articles per publisher

### 3.2 Satire Diagnostic N=4
- **Scope**: Only 4 satirical articles evaluated
- **Impact**: No firm conclusions about satire detection rates; diagnostic is exploratory only
- **Severity**: HIGH - Claims about satire based on N=4 are overreaching
- **Fix**: Expand satire benchmark significantly

### 3.3 Wilson CI May Be Wide for Small Samples
- **Scope**: Wilson score intervals for accuracy; bootstrap CIs for Macro F1
- **Impact**: With small test sets (e.g., N=20), CIs will be wide; results may look inconclusive
- **Severity**: LOW - CIs correctly reflect uncertainty; no fix needed
- **Fix**: Report CIs transparently; increase sample sizes

### 3.4 No Hyperparameter Optimization
- **Scope**: Models use fixed parameters; no grid search or random search
- **Impact**: Model performance may not be optimal; comparison across models may be unfair
- **Severity**: LOW - Consistent parameter settings enable fair comparison; not the study focus
- **Fix**: Could add hyperparameter tuning in future work

### 3.5 Single Seed Reproducibility
- **Scope**: Experiments use one random seed (42); no multiple-seed averaging
- **Impact**: Results may vary with different seeds; no variability assessment
- **Severity**: LOW - Seed is configurable and documented; multiple seeds would be better
- **Fix**: Document seed; run multiple seeds in future work
- **Impact**: Model performance may not be optimal; comparison across models may be unfair
- **Severity**: LOW - Consistent parameter settings enable fair comparison; not the study focus
- **Fix**: Could add hyperparameter tuning in future work

### 2.9 Single Seed Reproducibility
- **Scope**: Experiments use one random seed (42); no multiple-seed averaging
- **Impact**: Results may vary with different seeds; no assessment of variability
- **Severity**: LOW - Seed is configurable and documented; multiple seeds would be better
- **Fix**: Run experiments with multiple seeds and report mean/std
- **Severity**: CRITICAL - This is the primary leakage issue identified
- **Fix**: Use group-aware splits or report generalization gap between split types

### 2.2 Tokenizer/Vectorizer Fitting Leakage
- **Scope**: SimpleTokenizer and TF-IDF vectorizer fitted on entire dataset before split
- **Impact**: Test article words directly influence vocabulary; performance inflated by design
- **Severity**: CRITICAL - Direct data leakage
- **Fix**: Fit only on training data after split (requires code changes)

### 2.3 Opt-In Publisher Artifact Stripping
- **Scope**: `strip_publisher_cues` is opt-in via `--strip-cues` flag, default preserves cues
- **Impact**: Models trained with cues learn Reuters watermark; models without cues may perform differently
- **Severity**: HIGH - Makes results non-reproducible across different flag settings
- **Fix**: Make cue stripping the default behavior

### 2.4 Sparse Saturation Diagnostics
- **Scope**: Satire diagnostic based on N=4 examples only
- **Impact**: Cannot support statistically meaningful conclusions about model behavior on satire
- **Severity**: MEDIUM - Affects diagnostic claims but not primary evaluation
- **Fix**: Expand satire dataset with properly labeled examples

### 2.5 Fact-Checking Orgs Labeled as Publishers
- **Scope**: PolitiFact, Snopes labeled as `publisher` in external benchmark
- **Impact**: Blurs line between news publishers and fact-checking organizations; category confounding
- **Severity**: HIGH - Affects publisher-based analysis validity
- **Fix**: Separate fact-checking orgs from news publishers in analysis

### 2.6 Group-Aware Splitting Not Integrated
- **Scope**: LOPO evaluation exists in separate script but not integrated into main training pipeline
- **Impact**: Default training uses random splits with unmeasured publisher leakage
- **Severity**: HIGH - Users must separately run LOPO; not part of standard workflow
- **Fix**: Integrate LOPO into main training pipeline as standard evaluation

### 2.7 No Temporal Generalization Assessment
- **Scope**: No evaluation of model performance over time; all ISOT data from same time period
- **Impact**: Cannot distinguish static learning from genuine generalization
- **Severity**: MEDIUM - Limits understanding of model durability
- **Fix**: Requires temporal data that is currently unavailable
- **Scope**: The ISOT dataset contains 201 articles from 2016-2017, scraped primarily from Reuters.com for real articles and from blogs/partisan forums for fake articles
- **Limitation**: This is a convenience sample, not a probability sample of real-world fake news
- **Impact**: Performance on ISOT may not generalize to other domains, time periods, or languages
- **Fix**: Not fixable without a completely different dataset; document and report limitations

### 1.2 Publisher Distribution Is Highly Skewed
- **Scope**: Real articles dominated by Reuters; fake articles from diverse blog sources
- **Limited publisher coverage**: Only a few publisher types represented
- **Impact**: Models may learn reporter-specific styles rather than generalizable features
- **Fix**: Not easily fixable; would require a different data collection strategy

### 1.3 Label Noise and Boundary Uncertainty
- **Scope**: Some articles may have ambiguous ground truth; the real/fake binary is oversimplified
- **Impact**: Model performance may reflect label noise rather than actual classification difficulty
- **Fix**: Not fixable within current framework; acknowledge in all reporting

### 1.4 Small Sample Size
- **Scope**: Even the full ISOT dataset has only 201 articles; external benchmark has 36
- **Impact**: Low statistical power; confidence intervals are wide; results may not be replicable
- **Fix**: Not fixable without collecting more data; report sample sizes and CIs explicitly

### 1.5 Temporal Stagnation
- **Scope**: ISOT data from 2016-2017; external benchmark from 2022-2023; no current data
- **Impact**: Models evaluated on stale data; cannot assess temporal generalization or drift
- **Fix**: Not fixable without new data collection; document temporal bounds