"""Shared dataset schema and text construction."""
import hashlib
import re
from pathlib import Path

import pandas as pd


def validate_frame(df, text_column='text', label_column='label', require_both=True):
    required = [text_column] + ([label_column] if label_column else [])
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Dataset is empty")
    if df[text_column].isna().any() or not df[text_column].map(lambda t: isinstance(t, str) and bool(t.strip())).all():
        raise ValueError("Article text must be nonempty strings")
    if label_column:
        if df[label_column].isna().any() or not df[label_column].isin([0, 1]).all():
            raise ValueError("Labels must be binary: 0=Real, 1=Fake")
        if require_both and df[label_column].nunique() != 2:
            raise ValueError("Dataset must contain both labels")


def article_text(df, text_column='text'):
    """Keep a newline so a body dateline can be removed without deleting a headline."""
    text = df[text_column]
    if 'title' in df.columns:
        return df['title'].fillna('').astype(str) + '\n' + text
    return text.copy()


def normalized_text(text):
    return re.sub(r'\s+', ' ', text.strip().casefold())


def file_sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
