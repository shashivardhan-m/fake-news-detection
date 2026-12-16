import argparse
import difflib
import json
import os
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from data_utils import normalized_text, validate_frame, article_text
from sklearn.metrics.pairwise import cosine_similarity


def audit_reuters_cues_exact(df, text_column='text', label_column='label'):
    """
    Directly audits exact Reuters cue counts and percentages on the dataset.
    Reports full contingency table and performance of the heuristic rule.
    """
    dateline_patterns = [
        re.compile(r'^[A-Z\s,/–\-]+(?:\([A-Za-z\s,/–\-]+\))?\s*\(Reuters\)\s*[-—–]', re.IGNORECASE),
        re.compile(r'^\(Reuters\)\s*[-—–]', re.IGNORECASE),
        re.compile(r'\b(?:WASHINGTON|LONDON|PARIS|MOSCOW|BERLIN|GENEVA|BEIJING|NEW YORK)\s+\(Reuters\)\b', re.IGNORECASE),
    ]
    reuters_word_pattern = re.compile(r'\breuters\b', re.IGNORECASE)

    real_df = df[df[label_column] == 0]
    fake_df = df[df[label_column] == 1]

    n_real = len(real_df)
    n_fake = len(fake_df)
    total = len(df)

    real_dateline_matches = 0
    real_word_matches = 0
    fake_dateline_matches = 0
    fake_word_matches = 0

    for text in real_df[text_column].astype(str):
        if any(p.search(text) for p in dateline_patterns):
            real_dateline_matches += 1
        if reuters_word_pattern.search(text):
            real_word_matches += 1

    for text in fake_df[text_column].astype(str):
        if any(p.search(text) for p in dateline_patterns):
            fake_dateline_matches += 1
        if reuters_word_pattern.search(text):
            fake_word_matches += 1

    # Contingency matrix for "reuters in text" heuristic predicting Real (0)
    # y_true: Real=0, Fake=1
    # heuristic predicts Real (0) if reuters in text, Fake (1) otherwise
    tp_real = real_word_matches                 # Correctly identified Real
    fn_real = n_real - real_word_matches        # Real predicted as Fake
    fp_real = fake_word_matches                 # Fake predicted as Real
    tn_real = n_fake - fake_word_matches        # Correctly identified Fake

    heuristic_accuracy = (tp_real + tn_real) / total if total > 0 else 0.0

    return {
        'total_articles': total,
        'real_count': n_real,
        'fake_count': n_fake,
        'real_with_exact_dateline': {
            'count': real_dateline_matches,
            'percentage': round((real_dateline_matches / n_real * 100), 2) if n_real else 0.0,
        },
        'real_with_reuters_word': {
            'count': real_word_matches,
            'percentage': round((real_word_matches / n_real * 100), 2) if n_real else 0.0,
        },
        'fake_with_exact_dateline': {
            'count': fake_dateline_matches,
            'percentage': round((fake_dateline_matches / n_fake * 100), 2) if n_fake else 0.0,
        },
        'fake_with_reuters_word': {
            'count': fake_word_matches,
            'percentage': round((fake_word_matches / n_fake * 100), 2) if n_fake else 0.0,
        },
        'heuristic_contingency_table': {
            'true_real_predicted_real (TP)': tp_real,
            'true_real_predicted_fake (FN)': fn_real,
            'true_fake_predicted_real (FP)': fp_real,
            'true_fake_predicted_fake (TN)': tn_real,
        },
        'heuristic_accuracy': round(float(heuristic_accuracy), 4),
        'heuristic_sensitivity_real': round(float(tp_real / n_real), 4) if n_real else 0.0,
        'heuristic_specificity_fake': round(float(tn_real / n_fake), 4) if n_fake else 0.0,
    }


def _similarity_pairs(texts, threshold=0.88, block_size=128):
    """Fixed, stateless hashing; do not fit IDF on held-out documents.

    Sparse blocks bound peak memory instead of allocating an N x N matrix.
    This remains quadratic in worst-case runtime.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    vectorizer = HashingVectorizer(n_features=2**18, alternate_sign=False,
                                   ngram_range=(1, 2), norm='l2')
    X = vectorizer.transform(texts)
    for start in range(0, X.shape[0], block_size):
        block = (X[start:start + block_size] @ X.T).tocoo()
        for r, c, value in zip(block.row, block.col, block.data):
            i = start + int(r)
            if i < c and value >= threshold - 1e-12:
                yield i, int(c), float(min(1, value))


def audit_duplicates_and_contamination(df, text_column='text', label_column='label', near_dup_threshold=0.88):
    validate_frame(df, text_column, label_column, require_both=False)
    texts = df[text_column].map(normalized_text).tolist()
    labels = df[label_column].values
    exact_count = len(texts) - len(set(texts))
    groups = pd.DataFrame({'key': texts, 'label': labels}).groupby('key')['label'].nunique()
    count, sample = 0, []
    for i, j, sim in _similarity_pairs(texts, near_dup_threshold):
        count += 1
        if len(sample) < 5:
            sample.append({'index_1': i, 'index_2': j, 'similarity': round(sim, 4),
                           'same_label': bool(labels[i] == labels[j]),
                           'label_1': int(labels[i]), 'label_2': int(labels[j])})
    return {
        'total_rows': len(texts), 'exact_duplicates_count': exact_count,
        'exact_duplicate_rate': round(exact_count / len(texts) * 100, 2),
        'cross_label_contradiction_count': int((groups > 1).sum()),
        'near_duplicate_pairs_found': count, 'near_duplicate_threshold': near_dup_threshold,
        'similarity_method': 'fixed hashed unigrams/bigrams cosine',
        'sample_near_duplicate_pairs': sample,
    }


def clean_and_deduplicate_dataset(df, text_column='text', label_column='label', drop_near_duplicates=True, threshold=0.88):
    """Remove identical rows and near duplicates; quarantine conflicting pairs."""
    validate_frame(df, text_column, label_column, require_both=False)
    initial_len = len(df)
    cleaned = df.copy()
    cleaned['_duplicate_key'] = cleaned[text_column].map(normalized_text)
    conflicting = cleaned.groupby('_duplicate_key')[label_column].transform('nunique') > 1
    exact_conflicts = int(conflicting.sum())
    cleaned = cleaned.loc[~conflicting].drop_duplicates('_duplicate_key').drop(columns='_duplicate_key')
    exact_dropped = initial_len - len(cleaned) - exact_conflicts
    near_conflicts = set()
    if drop_near_duplicates and len(cleaned) > 1:
        texts = cleaned[text_column].map(normalized_text).tolist()
        labels = cleaned[label_column].to_numpy()
        # Quarantine both sides of every high-similarity conflicting-label pair.
        for i, j, _ in _similarity_pairs(texts, threshold):
            if labels[i] != labels[j]:
                near_conflicts.update((i, j))
        if near_conflicts:
            cleaned = cleaned.iloc[[i for i in range(len(cleaned)) if i not in near_conflicts]]
        texts = cleaned[text_column].map(normalized_text).tolist()
        # Remove one endpoint of every remaining near-duplicate edge.
        # We intentionally drop the later endpoint even if its earlier neighbor
        # was itself dropped; this is conservative and order-dependent.
        dropped = {j for i, j, _ in _similarity_pairs(texts, threshold)} if texts else set()
        cleaned = cleaned.iloc[[i for i in range(len(cleaned)) if i not in dropped]]
    return cleaned.copy(), {
        'initial_count': initial_len, 'final_count': len(cleaned),
        'removed_count': initial_len - len(cleaned),
        'exact_duplicates_removed': exact_dropped,
        'conflicting_exact_rows_quarantined': exact_conflicts,
        'conflicting_near_rows_quarantined': len(near_conflicts),
        'near_duplicate_threshold': threshold,
    }


def overlap_report(train_texts, test_texts, threshold=0.88, block_size=128):
    """Report observed exact and near overlaps against the actual training corpus."""
    train_texts = [normalized_text(t) for t in train_texts]
    test_texts = [normalized_text(t) for t in test_texts]
    exact = set(train_texts)
    vec = HashingVectorizer(n_features=2**18, alternate_sign=False, ngram_range=(1, 2), norm='l2')
    X, Y = vec.transform(train_texts), vec.transform(test_texts)
    near = set()
    for start in range(0, len(test_texts), block_size):
        values = (Y[start:start+block_size] @ X.T).tocoo()
        near.update(start + int(r) for r, value in zip(values.row, values.data) if value >= threshold - 1e-12)
    return {'exact_overlap_test_rows': sum(t in exact for t in test_texts),
            'near_overlap_test_rows': len(near), 'threshold': threshold,
            'train_rows': len(train_texts), 'test_rows': len(test_texts)}


def main():
    parser = argparse.ArgumentParser(description="Audit dataset for publisher cue leakage, duplicates, and contamination")
    parser.add_argument('--dataset', type=str, default='data/sample_isot.csv', help='Path to dataset CSV')
    args = parser.parse_args()

    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_dir, args.dataset) if not os.path.isabs(args.dataset) else args.dataset

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    validate_frame(df)

    print(f"\n{'=' * 65}")
    print(f"AUDITING DATASET: {os.path.basename(data_path)} ({len(df)} articles)")
    print(f"{'=' * 65}")

    print("\n--- 1. Exact Reuters Cue Frequency Audit ---")
    cues_report = audit_reuters_cues_exact(df)
    print(json.dumps(cues_report, indent=2))

    print("\n--- 2. Duplicate & Near-Duplicate Contamination Audit ---")
    dup_report = audit_duplicates_and_contamination(df)
    print(json.dumps(dup_report, indent=2))

    out_file = os.path.join(project_dir, 'models', 'dataset_audit_report.json')
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, 'w') as f:
        json.dump({'cues_audit': cues_report, 'duplicate_audit': dup_report}, f, indent=2)

    print(f"\nAudit complete! Saved detailed report to: {out_file}")


if __name__ == '__main__':
    main()
