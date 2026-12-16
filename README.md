# Fake News Detection & Generalization Forensics

An exploratory NLP project investigating how source markers, duplicate articles and evaluation splits influence text classification. It compares TF-IDF models with optional custom neural models. **It does not fact-check claims or establish whether news is true.**

## Status

The original results were audited on 16 December 2026. The repository contains a **demo fixture, not a documented representative sample of the full ISOT corpus**. The fixture has 200 rows but only 20 distinct article bodies (10 per class); after deduplication, the standard run trains on 16 and tests on 4. The separate 36-row benchmark has unverified text/source provenance. None of these numbers establish real-world reliability.

| Experiment | Audited demo result (seed 42) | Interpretation |
|---|---:|---|
| In-domain holdout, logistic regression | 2/4 (50%) | Smoke test only |
| External diagnostic, logistic regression | 25/36 (69.44%) | Exploratory; Wilson 95% CI 53.1–82.0% |
| External diagnostic, linear SVM | 28/36 (77.78%) | Exploratory; not a recommended model selection basis |
| Group-held-out CV, logistic regression | 28/36 (77.78%) | Separate CV within the 36-row benchmark |

See [audit findings](AUDIT_REPORT.md), [limitations](LIMITATIONS.md), and [recorded demo runs](reports/audit_demo_results.json). Earlier reported 75% external and 80.56% LOPO scores are historical, not reproduced by the revised pipeline. The original documentation remains in [repository history](https://github.com/shashivardhan-m/fake-news-detection/tree/749ddb2f12b2aa9b7857abc3a5d4eaff3cb84288).

## Research-grade experiment workflow

A separate, fail-closed workflow prepares the authorized full ISOT corpus, optional AVeriTeC claim diagnostic, and user-reviewed article benchmark. It supports five-seed random, temporal, publisher/event-group holdouts, independent calibration/validation/test, optional pinned pretrained DistilBERT, confidence and lexical-novelty diagnostics, abstention and error exports. **No full-corpus or reviewed-benchmark results are claimed yet.** Follow [the research protocol](RESEARCH_PROTOCOL.md) to acquire data, run experiments and understand blocked gates.

## Quick start (Python 3.12 recommended)

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
pip install -r requirements-core.txt
python src/train.py
python src/external_eval.py
python src/publisher_held_out.py
python src/dataset_audit.py
python src/leakage_experiments.py
python src/predict.py "The agency published its annual report after officials reviewed the figures and announced a revised schedule for public consultation." --model lr
python -m unittest discover -s tests -p test_audit_regressions.py -v
```

To run with the full ISOT files, obtain them from an authorized dataset source and put `True.csv` and `Fake.csv` at the repository root. Both are required together; otherwise the bundled demo is used. Validate provenance, licensing, and labels before using results. Do not publish the raw corpus or training-text artifacts without permission.

Optional features:

```bash
pip install -r requirements.txt
python src/train.py --train-lstm --train-transformer --epochs 5
streamlit run app/app.py
pytest tests -q
```

The transformer is a **custom encoder trained from scratch**, not pretrained DistilBERT. Historical aliases should not be used to describe the architecture in a CV.

## Methodology

- Exact and near-duplicate detection, with contradictory labels quarantined; fixed hashing avoids learning IDF from held-out data during corpus curation.
- TF-IDF is fitted on training data and independently within each classical cross-validation fold.
- Publisher marker stripping is the default. Neural, external, CLI and app inputs use the same versioned preprocessing policy.
- Random-split scores are in-domain diagnostics. The separate group-held-out experiment trains on five of the six supplied groups and evaluates on the sixth. It does not test a fixed ISOT-trained classifier.
- External diagnostics record sample counts, uncertainty intervals, per-group and category results, predictions, and actual text-overlap checks.
- Short or entirely out-of-vocabulary input returns an insufficient-information state. Model class scores and feature attributions are not evidence of factuality.

## Repository guide

| Path | Purpose |
|---|---|
| `src/train.py` | Model training, validation and run metadata |
| `src/dataset_audit.py` | Duplicate, publisher cue and overlap audit |
| `src/publisher_held_out.py` | Group-held-out cross-validation |
| `src/external_eval.py` | External and satire diagnostics |
| `src/predict.py`, `app/app.py` | Shared inference and demo UI |
| `tests/` | Unit and regression tests |
| `models/` | Generated local artifacts (ignored by Git) |

Only load locally generated, trusted model artifacts. The new version requires retraining; old joblib and neural checkpoints are not compatible with the audited preprocessing manifest.
