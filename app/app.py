"""Streamlit demo for exploratory model behavior, not factual verification."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from models import FakeNewsModel, MODEL_CONFIGS
from predict import FACT_CHECK_DISCLAIMER, predict_news, predict_all_models
from run_config import read_config

st.set_page_config(page_title="Veritas — News Classification", page_icon="🔍", layout="wide")
st.title("Veritas: News classification experiments")
st.info(FACT_CHECK_DISCLAIMER)
models_dir = ROOT / 'models'


def read_json(name):
    path = models_dir / name
    return json.loads(path.read_text()) if path.exists() else {}


try:
    config = read_config(models_dir)
except (FileNotFoundError, ValueError) as exc:
    st.warning(str(exc))
    st.code('python src/train.py')
    st.stop()

if config.get('demo_fixture'):
    st.warning("Demo training fixture: only a small number of distinct articles. Do not use these scores for factual decisions.")
st.caption(f"Training data: {config['train_rows']} rows • Holdout: {config['test_rows']} rows • Publisher cue stripping: {config['strip_cues']}")

names = {k: FakeNewsModel.get_display_name(k) for k in [*MODEL_CONFIGS, 'ensemble']}
names.update(lstm='Bidirectional LSTM', transformer='Custom Transformer Encoder')
keys = config['model_keys']
tab1, tab2, tab3 = st.tabs(["Analyze article", "Compare models", "Experiment results"])
with tab1:
    selected = st.selectbox("Classifier", keys, format_func=names.get)
    article = st.text_area("Article headline and body", height=240, max_chars=30000)
    explain = st.checkbox("Show model feature attributions", value=False)
    if st.button("Analyze", type="primary"):
        try:
            result = predict_news(article, selected, explain=explain)
            if not result['input_sufficient']:
                st.warning(result['length_warning'])
            else:
                st.subheader(f"Model label: {result['label']}")
                a, b = st.columns(2)
                a.metric("Real-class score", f"{result['probability']['real']:.1%}")
                b.metric("Fake-class score", f"{result['probability']['fake']:.1%}")
                st.caption("Model scores measure learned dataset patterns, not the probability that a factual claim is true.")
                breakdown = result['explanations']
                if breakdown:
                    st.caption(breakdown['disclaimer'])
                    rows = breakdown['real_evidence'] + breakdown['fake_evidence']
                    if rows:
                        st.dataframe(pd.DataFrame(rows), hide_index=True)
                    else:
                        st.write("Feature attributions unavailable for this model.")
            if result['publisher_cues_found']:
                st.caption("Possible source/style cues: " + ', '.join(result['publisher_cues_found']))
            if result['risk_flags']:
                st.write("Stylistic observations (not evidence of falsehood)")
                for flag in result['risk_flags']:
                    st.write("- " + flag)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            st.error(str(exc))

with tab2:
    compare_article = st.text_area("Text to compare", height=180, max_chars=30000)
    if st.button("Compare"):
        try:
            rows = []
            for name, result in predict_all_models(compare_article).items():
                score = result['probability']
                rows.append({'Model': name, 'Label': result['label'],
                             'Real score': score['real'] if score else None,
                             'Fake score': score['fake'] if score else None})
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            st.error(str(exc))

with tab3:
    st.subheader("In-domain holdout (not proof of generalization)")
    results = read_json('results.json')
    if results:
        st.dataframe(pd.DataFrame(results).T)
    st.subheader("External diagnostic")
    st.caption("The bundled 36-row benchmark has unverified source provenance. Its results are exploratory.")
    external = read_json('external_eval_results.json')
    rows = [{'Model': name, 'Accuracy': data['metrics']['accuracy'],
             'Macro F1': data['metrics']['macro_f1'],
             'N': data['metrics']['confidence_intervals']['sample_size']}
            for name, data in external.items() if isinstance(data, dict) and 'metrics' in data]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.write("No external evaluation for this run.")
    if external.get('_metadata'):
        with st.expander("External overlap and provenance status"):
            st.json(external['_metadata'])
    st.subheader("Leakage and held-out-group diagnostics")
    st.caption("These reports are separate experiments; regenerate after changing the dataset.")
    leakage = read_json('leakage_report.json')
    if leakage:
        st.json(leakage['heuristic_baseline'])
    lopo = read_json('publisher_held_out_report.json')
    if lopo:
        st.dataframe(pd.DataFrame(lopo['per_held_out_publisher_results']), hide_index=True)
    with st.expander("Run configuration"):
        st.json(config)
