# Research protocol and outstanding evidence

This is an experimental text classifier. ISOT labels reflect the corpus construction, not independently established factual truth. Corpus classification cannot verify an individual claim. Nothing in the research runner changes that.

## Status

| Gate | Status |
| --- | --- |
| Full ISOT acquisition | Implemented; download and actual corpus audit not demonstrated in the coding environment |
| Article-level external benchmark (500–1,000 reviewed articles) | Blocked: no independently reviewed article file supplied |
| AVeriTeC (500–1,000 balanced claims) | Acquisition and selection implemented; actual downloaded benchmark not demonstrated in the coding environment |
| In-domain, temporal, group and five-seed protocols | Implemented; full-corpus runs not demonstrated |
| Pretrained DistilBERT, custom BiLSTM/encoder | Optional implementation; full-corpus training not demonstrated |
| Calibration, lexical novelty, abstention, sensitivity tests, error exports | Implemented; regression fixtures demonstrate mechanics only |
| Human-reviewed paraphrases and group metadata | Blocked until reviewed inputs supplied |

No new accuracy or robustness numbers are claimed. The original 200-row fixture and unverified 36-row external benchmark are smoke/diagnostic data, not part of the research runner.

## 1. Obtain authorized research data

Read the source terms and confirm your authorization before acquisition. Do not commit raw texts. Official sources:

- [ISOT Fake News Dataset — University of Victoria](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/). The official archive is linked from the dataset page. Its standard True.csv and Fake.csv contain 21,417 and 23,481 rows respectively; the loader rejects truncated substitutes.
- [AVeriTeC — FEVER](https://fever.ai/dataset/averitec.html) and [authors' repository](https://github.com/MichSchli/AVeriTeC). Dataset paper: Schlichtkrull, Guo and Vlachos, 2023, *AVeriTeC: A Dataset for Real-world Claim Verification with Evidence from the Web*. Review the CC BY-NC 4.0 dataset terms. Claims, not full articles; we use train/development annotations as a separate external diagnostic only, never as ISOT training or tuning input. Supported = 0; Refuted = 1; insufficient and conflicting evidence verdicts excluded. Required date, fact-check URL and evidence URL; original URL retained when available. URLs are schema-validated, not independently live-verified. Balanced sampling is deterministic (seed 42), exact contradictory claims quarantined.

```bash
pip install -r requirements-core.txt
python src/research_data.py --download-isot --acknowledge-terms
# Or use an authorized local ZIP/directory:
python src/research_data.py --isot /path/to/ISOT.zip --acknowledge-terms
python src/research_data.py --download-averitec --acknowledge-terms
# Or pass locally downloaded official train.json and dev.json:
python src/research_data.py --averitec /path/train.json /path/dev.json --claim-size 500 --acknowledge-terms
```

Each manifest records input and prepared SHA-256 hashes, source, filters and counts. A checksum proves reproducibility against those bytes, not authorization or authenticity by itself. Exact duplicate grouping removes publisher markers first; near-duplicates use deterministic word-trigram SimHash candidates and verified Jaccard >=0.85, then retain one representative per connected component. Contradictory groups are quarantined. This is not exhaustive: oversized buckets are reported and skipped; the candidate budget fails explicitly. Cross-corpus near-duplicate checking uses hashed trigram cosine candidates and exact Jaccard verification. It cannot detect a short claim embedded inside a whole article or all paraphrases.

## 2. Collect a reviewed article benchmark

Use a CSV with this header, retaining records locally:

```
id,text,label,date,publisher,event_id,original_url,fact_check_url,evidence_url,reviewer,license_status
```

For each article, locate the original, independently check the claim(s) and record the evidence, date, publisher, event identifier, reviewer, and permission status (`permitted` or `research-use`). Label 0 means real-class and 1 fake-class under a documented annotation rubric; exclude mixed/uncertain articles. Aim for 500–1,000 distinct articles, at least 100 per class, diverse publishers/topics and dates. Review disagreements with a second human and retain the review log privately. The loader checks schema, URLs, duplicates, labels, class counts and user-attested permission status. It does not establish that the reviewer actually verified evidence. Never generate articles with an LLM to fill the benchmark.

```bash
python src/research_data.py --reviewed-articles /path/reviewed.csv --acknowledge-terms
```

ISOT does not provide reliable publisher/event identifiers across both classes. Group holdouts are BLOCKED by default rather than inferring group labels from class or subject. To supply audited metadata, use a CSV containing deduplicated article `id,publisher,event_id,reviewer,source_url`, then repeat ISOT preparation with `--isot-metadata /path/metadata.csv`. IDs are in the prepared ISOT CSV. Missing group data blocks that protocol.

## 3. Run experiments

```bash
# Five fixed seeds, all classical models, all split protocols:
python src/research_experiments.py --out research_runs/classical
# Smaller real-data run:
python src/research_experiments.py --out research_runs/first --models lr svm --splits random temporal
# Neural models (CPU may be slow; GPU recommended):
pip install -r requirements-research-neural.txt
python src/research_experiments.py --out research_runs/neural --models lstm custom_transformer --splits random --epochs 3
# Pretrained model: choose a reviewed 40-character model commit from
# https://huggingface.co/distilbert/distilbert-base-uncased/tree/main
python src/research_experiments.py --out research_runs/distilbert --models distilbert --splits random --transformer-revision YOUR_PINNED_COMMIT --epochs 2
```

The manual GitHub Actions workflow can acquire ISOT and (optionally) AVeriTeC once merged into the default branch. It runs LR/SVM only and uploads aggregate JSON, not raw text. It requires the explicit terms checkbox and does not run automatically on PRs.

Train about 60%, calibrate 10%, select/choose abstention on validation 10%, test 20%. Random stratification is an in-domain diagnostic. Temporal splits are chronological date buckets, excluding and counting missing dates; same-day records never cross partitions. Temporal memberships repeat across seeds (only stochastic training changes). Group splits use disjoint publisher/event identifiers and can be imbalanced; impossible partitions block. Classical TF-IDF and neural tokenizers fit on training only. Fixed pretrained tokenizer weights are loaded from the pinned model commit; model fine-tuning uses training only. No test or external model-selection feedback. Calibrators fit a separate calibration partition; ensemble averages calibrated components (not independently calibrated). Selective coverage threshold targets 80% on validation, not accuracy. A separate train-only lexical novelty proxy flags unusually unseen vocabulary; threshold is the validation 95th percentile. It is not semantic OOD detection.

Outputs: dataset/config hashes, seed, software versions, partition IDs, validation-selected model, accuracy, macro F1, per-class precision/recall/F1, confusion matrices, ROC-AUC, log loss, Brier, ECE, Wilson accuracy and stratified-bootstrap macro-F1 intervals, risk/coverage curves as threshold tables, per-source diagnostics when enough records exist, and per-ID error exports. Intervals assume independent observations and do not model event/source correlation. Repeated seeds are dependent experiments, not independent evidence. Missing external articles means the run remains PARTIAL, even if in-domain results exist. No chart or result may be advertised as a full-corpus outcome until generated.

Source-marker invariance and negation/number sensitivity tests run on the selected model. Changes in truth can result from negation/number edits: flip rate is a descriptive statistic, not accuracy. Human-reviewed label-preserving paraphrases may be supplied with `--paraphrases /path/reviewed_pairs.csv` (columns `id,paraphrase,reviewer`); matching held-out records only. If none supplied, that check is BLOCKED. Keep exact data and reports private unless the license allows sharing.

## 4. Interpret and publish

Review the error IDs and raw source evidence privately; include false positives, false negatives, uncertainty and cross-domain failures in a model card. Report the actual dataset version, sample counts, splits, confidence intervals and negative results. Do not tune based on the external test set. Clinical, legal, political, and other high-stakes use requires independent evidence and human review, not a class prediction. This project does not implement open-web evidence retrieval or validated factual verification.
