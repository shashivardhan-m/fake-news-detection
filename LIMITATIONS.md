# Limitations

- Only 20 distinct unverified bodies in the bundled training fixture. A four-row holdout is suitable for testing code, not estimating population-level accuracy.
- The full ISOT files were not present in the audited repository; no full-corpus metrics were verified.
- External benchmark: only 36 rows, six nominal groups, unverified provenance and labels, uneven topic/genre composition. Wilson intervals assume independent observations; cluster structure can make them optimistic.
- LOPO uses annotated groups, not necessarily verified original publishers. Group balance cannot eliminate all confounders.
- Surface text models cannot verify factual claims, context, evidence, or intent. Satire and ambiguous cases require separate handling.
- Stateless hash similarity detects some duplicates but cannot rule out paraphrase/event overlap. Conservative quarantine is order-dependent and may discard legitimate minimally different claims; inspect such rows when building the research corpus.
- Default runs use one seed and fixed hyperparameters. Further validation and external calibration are needed.
- Joblib and model checkpoints are trusted local artifacts only. Version changes require retraining.
- Neural architecture corrections, SHAP tree attribution and UI have not been runtime-tested in this environment. Full dataset scale and resource usage are untested.


The separate full-corpus research runner and reviewed external benchmark requirements are documented in [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md). Code paths and regression fixtures are not a substitute for executed full-data experiments.
