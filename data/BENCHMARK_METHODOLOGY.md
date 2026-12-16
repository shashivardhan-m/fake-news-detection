# External benchmark status

The 36-row CSV contains six nominal groups balanced at three records per class. It is retained unchanged for reproducibility but treated as an **exploratory diagnostic, not a verified independent benchmark**. The four satire examples are separate.

Fields include IDs, group, publisher category, title, text, dates, binary label, verdict, verification URL, notes, and domain. A group or verification URL does not necessarily identify the publisher of a claim. The notes and URLs have not been independently checked against the actual input excerpts; publication dates and verdicts require verification.

Before a research release:
- Verify each URL, compare the exact claim and label to its underlying evidence and document original source and verification outlet separately.
- Record whether input is original text, a licensed excerpt or a paraphrase; record its license and annotation review.
- Exclude or separately report ambiguous cases, satire and source/genre-confounded examples.
- Freeze a larger independent benchmark before model/threshold selection. Check normalized exact and near-text overlap and group event-related claims together.
- Preserve the existing files and report historical results separately from new, verified experiments.
