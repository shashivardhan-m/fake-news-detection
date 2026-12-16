"""Dependency-light regression tests for the audited classical pipeline."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data_utils import article_text, validate_frame
from dataset_audit import clean_and_deduplicate_dataset, overlap_report
from evaluation import ModelEvaluator
from external_eval import evaluate_on_external_dataset, wilson_score_interval
from feature_extraction import FeatureExtractor
from explainability import explain_prediction_breakdown
from predict import predict_news
from preprocessing import TextPreprocessor, PREPROCESSING_VERSION
from publisher_held_out import run_publisher_held_out_experiment
from run_config import make_preprocessor


class AuditRegressions(unittest.TestCase):
    def test_fixture_is_only_twenty_unique_bodies(self):
        df = pd.read_csv(ROOT / 'data/sample_isot.csv')
        self.assertEqual(len(df), 200)
        self.assertEqual(df.text.nunique(), 20)

    def test_title_survives_dateline_removal(self):
        df = pd.DataFrame({'title': ['Important headline'], 'text': ['WASHINGTON (Reuters) - Senate votes today']})
        clean = TextPreprocessor().preprocess(article_text(df).iloc[0])
        self.assertIn('headline', clean)
        self.assertIn('senate', clean)
        self.assertNotIn('reuters', clean)
        self.assertNotIn('washington', clean)

    def test_negation_and_digits(self):
        clean = TextPreprocessor().preprocess("It didn’t rise by 5 percent. It won't drop.")
        self.assertIn('not', clean.split())
        self.assertIn('5', clean.split())
        extractor = FeatureExtractor(min_df=1)
        extractor.fit([clean])
        self.assertIn('5', extractor.get_feature_names())

    def test_duplicate_conflicts_quarantined(self):
        df = pd.DataFrame({'text': ['same article', ' SAME  ARTICLE ', 'repeat real article', 'repeat real article', 'unrelated fake claim'], 'label': [0, 1, 0, 0, 1]})
        clean, stats = clean_and_deduplicate_dataset(df, drop_near_duplicates=False)
        self.assertEqual(len(clean), 2)
        self.assertEqual(stats['conflicting_exact_rows_quarantined'], 2)
        self.assertEqual(stats['exact_duplicates_removed'], 1)

    def test_near_overlap_report(self):
        report = overlap_report(['unique real story', 'different fake story'], [' Unique real story ', 'wholly unrelated topic'])
        self.assertEqual(report['exact_overlap_test_rows'], 1)
        self.assertEqual(report['near_overlap_test_rows'], 1)

    def test_empty_and_invalid_data_rejected(self):
        for df in [pd.DataFrame({'text': [], 'label': []}), pd.DataFrame({'text': ['hello'], 'label': [2]}), pd.DataFrame({'text': [None], 'label': [0]})]:
            with self.assertRaises(ValueError):
                validate_frame(df)

    def test_ece_includes_zero(self):
        m = ModelEvaluator([1, 0], [0, 0], [0, 0])
        self.assertAlmostEqual(m.calculate_ece(), 0.5)
        self.assertEqual(m.get_confusion_matrix().shape, (2, 2))
        self.assertEqual(ModelEvaluator([0, 0], [0, 0], [0.1, 0.2]).get_confusion_matrix().shape, (2, 2))

    def test_cv_does_not_mutate_fitted_model(self):
        texts = np.array(['apple government', 'apple market', 'apple science', 'zebra conspiracy', 'zebra hoax', 'zebra rumor'])
        y = np.array([0, 0, 0, 1, 1, 1])
        pipe = make_pipeline(TfidfVectorizer(), LogisticRegression())
        pipe.fit(texts, y)
        before = pipe.predict_proba(texts).copy()
        ModelEvaluator.cross_validate_metrics(pipe, texts, y, cv=3)
        np.testing.assert_allclose(pipe.predict_proba(texts), before)

    def test_short_input_abstains_without_artifacts(self):
        with patch('predict._project_paths', return_value=('/not/there', '/not/there/models')):
            self.assertIsNone(predict_news('short text', 'lr')['prediction'])

    def test_manifest_incompatible_setting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'experiment_config.json'
            path.write_text(json.dumps({'complete': True, 'preprocessing_version': PREPROCESSING_VERSION, 'strip_cues': False}))
            prep, _ = make_preprocessor(directory)
            self.assertFalse(prep.strip_publisher_cues)
            with self.assertRaises(ValueError):
                make_preprocessor(directory, True)

    def test_empty_explanation_schema(self):
        self.assertFalse(explain_prediction_breakdown(object(), None, [])['has_publisher_shortcut_risk'])

    def test_wilson_interval(self):
        lo, hi = wilson_score_interval(27, 36)
        self.assertAlmostEqual(lo, .589, places=3)
        self.assertAlmostEqual(hi, .862, places=3)

    def test_lopo_pooled_predictions(self):
        df = pd.read_csv(ROOT / 'data/external_benchmark.csv')
        result = run_publisher_held_out_experiment(df)
        rows = result['out_of_fold_predictions']
        self.assertEqual(len(rows), len(df))
        self.assertEqual(len({r['id'] for r in rows}), len(df))
        self.assertAlmostEqual(sum(r['label'] == r['prediction'] for r in rows)/len(rows),
                               result['publisher_held_out_lopo_cv']['overall_accuracy'], places=4)

    def test_external_predictions_reconcile(self):
        df = pd.DataFrame({'id':['a','b','c','d'], 'text':['apple science', 'apple policy', 'zebra hoax', 'zebra scandal'], 'label':[0,0,1,1], 'publisher':['A','A','B','B']})
        preprocessor = TextPreprocessor()
        extractor = FeatureExtractor(min_df=1)
        X = extractor.fit_transform(df.text.map(preprocessor.preprocess))
        classifier = LogisticRegression().fit(X, df.label)
        result = evaluate_on_external_dataset('test', classifier, 'classical', extractor, df, preprocessor)
        self.assertEqual(len(result['predictions']), 4)
        self.assertEqual(result['metrics']['confidence_intervals']['correct_predictions'],
                         sum(r['label'] == r['prediction'] for r in result['predictions']))


if __name__ == '__main__':
    unittest.main()
