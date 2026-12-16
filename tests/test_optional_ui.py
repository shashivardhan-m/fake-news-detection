"""Optional integration smoke checks, run with Streamlit and SHAP installed."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))


class OptionalIntegrationTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("streamlit"),"Streamlit not installed")
    def test_streamlit_demo(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(ROOT/"app/app.py"),default_timeout=30).run()
        self.assertFalse(list(app.exception))
        if not (ROOT/"models/experiment_config.json").exists():
            self.assertTrue(list(app.warning))
            return
        app.text_area[0].set_value("Short").run()
        app.button[0].click().run()
        self.assertFalse(list(app.exception))
        self.assertTrue(list(app.warning))

    @unittest.skipUnless(importlib.util.find_spec("shap"),"SHAP not installed")
    def test_tree_explanation(self):
        import numpy as np
        from scipy.sparse import csr_matrix
        from sklearn.ensemble import RandomForestClassifier
        from explainability import explain_with_shap
        x=csr_matrix([[1.,0.],[2.,0.],[0.,1.],[0.,2.]])
        model=RandomForestClassifier(n_estimators=20,random_state=42).fit(x,np.array([0,0,1,1]))
        result=explain_with_shap(model,x[:1],["budget","rumor"])
        self.assertIsNotNone(result)
        self.assertTrue(len(result)>0)
