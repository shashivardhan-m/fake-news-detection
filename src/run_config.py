"""Read training metadata and reject incompatible or incomplete artifacts."""
import json
from pathlib import Path

from preprocessing import PREPROCESSING_VERSION, TextPreprocessor


def read_config(models_dir):
    path = Path(models_dir) / 'experiment_config.json'
    if not path.exists():
        raise FileNotFoundError("No completed training run. Run python src/train.py first.")
    config = json.loads(path.read_text())
    if config.get('preprocessing_version') != PREPROCESSING_VERSION or not config.get('complete'):
        raise ValueError("Legacy or incomplete training artifacts. Retrain using the current code.")
    return config


def make_preprocessor(models_dir, strip_cues=None):
    config = read_config(models_dir)
    expected = config['strip_cues']
    if strip_cues is not None and bool(strip_cues) != expected:
        raise ValueError("Preprocessing must match training. Retrain with the desired cue setting.")
    return TextPreprocessor(strip_publisher_cues=expected), config
