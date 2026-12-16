# Dataset methodology

## Bundled data
- `sample_isot.csv`: 200 rows; 100 per label. Exactly 20 distinct article bodies, with 10 per label. It has no original-source URL or reliable publisher grouping. Treat it as an unverified demonstration fixture, not a representative sample of ISOT.
- `external_benchmark.csv`: 36 rows; 18 per label; six nominal groups of six balanced rows. Groups include news organizations, fact-checking organizations and a mixed investigative group. Balance removes the group-label association by construction, not other source, topic, genre or language confounders.
- `satire_benchmark.csv`: four separate exploratory records. Satire is not equivalent to deceptive misinformation.

The supplied provenance fields have not been independently validated, and a verification URL is not evidence that the input text is the original article. No real-world or publisher-independent claims are justified.

## Corpus curation
1. Validate required columns and binary labels. Check source identifiers, content rights and original labels.
2. Normalize whitespace and case for equality checks; quarantine contradictory labels rather than silently keep a label.
3. Detect near duplicates with fixed hashed unigram/bigram cosine similarity (default 0.88). This is a heuristic, not a guarantee. It is conservative and order-dependent; very similar opposite-label rows are quarantined.
4. Deduplicate actual cleaned inputs too. Split and fit the learned model vectorizer only on training data.
5. Save dataset hashes, row counts, deduplication statistics and overlap results. Local training-text artifacts are ignored by Git.

## Research-grade replacement
Use an authorized full corpus and collect a larger independent benchmark with exact original source/claim URL, verification URL, publication and verification dates, permitted excerpt or source reference, label evidence, annotation reviewer and licensing information. Separate original publishers from fact-checkers and group related claims/events. Document ambiguous or excluded examples. Freeze dev and test splits before model selection.
