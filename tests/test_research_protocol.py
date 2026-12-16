"""Synthetic fixtures test mechanics only; never represent research evidence."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_data import deduplicate, identity, load_isot, load_averitec, parse_date
from research_experiments import (Blocked, split_frame, cross_overlap, evaluate_protocol,
                                  load_prepared, metrics, selective, choose_threshold)


def fixture(n=120):
    result=[]
    for i in range(n):
        label=i%2
        body=("municipal finances public budgets annual audited " if label==0 else
              "unverified conspiracy alleged secret invented rumor ") + f"record {i} topic"
        result.append({"id":str(i),"text":body,"label":label,"date":f"2020-{i//28+1:02d}-{i%28+1:02d}",
                       "publisher":f"publisher-{i//10}","event_id":f"event-{i//6}",
                       "duplicate_group":identity(body)})
    return pd.DataFrame(result)


class ResearchProtocolTest(unittest.TestCase):
    def test_full_corpus_required(self):
        with tempfile.TemporaryDirectory() as td:
            for name in ("True.csv","Fake.csv"):
                pd.DataFrame({"text":["demo"],"date":["2020-01-01"],"title":["test"],"subject":["test"]}).to_csv(Path(td)/name,index=False)
            with self.assertRaisesRegex(ValueError,"full corpus"):
                load_isot(td)

    def test_dates(self):
        self.assertEqual(parse_date("December 1, 2017"),"2017-12-01")
        self.assertEqual(parse_date("31-12-2020",dayfirst=True),"2020-12-31")
        self.assertEqual(parse_date("2020"),"")
        self.assertEqual(parse_date("June 2020"),"")
        self.assertEqual(parse_date("2020-02-30"),"")

    def test_duplicate_conflict_and_marker_normalization(self):
        df=fixture(6)
        df.loc[1,"text"]="WASHINGTON (Reuters) - "+df.loc[0,"text"]
        df.loc[3,"text"]=df.loc[2,"text"]
        df.loc[3,"label"]=0
        clean,report=deduplicate(df)
        self.assertEqual(report["exact_contradictory_rows"],2)
        self.assertEqual(report["exact_duplicates_removed"],1)
        self.assertEqual(len(clean),3)
        self.assertTrue(report["heuristic_not_exhaustive"])

    def test_random_and_groups_are_disjoint(self):
        df=fixture()
        for mode,col in [("random",None),("publisher","publisher"),("event","event_id")]:
            parts=split_frame(df,mode,42)
            self.assertEqual(sum(len(x) for x in parts.values()),len(df))
            if col:
                groups=[set(df.iloc[v][col]) for v in parts.values()]
                self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))

    def test_temporal_order(self):
        df=fixture()
        parts=split_frame(df,"temporal",42)
        ranges=[(df.iloc[v].date.min(),df.iloc[v].date.max()) for v in parts.values()]
        self.assertTrue(all(a[1]<b[0] for a,b in zip(ranges,ranges[1:])))

    def test_missing_metadata_blocks(self):
        df=fixture()
        df["publisher"]=""
        with self.assertRaises(Blocked):
            split_frame(df,"publisher",42)

    def test_overlap(self):
        df=fixture(6)
        other=pd.DataFrame({"text":[df.text.iloc[0],"WASHINGTON (Reuters) - "+df.text.iloc[1],
                                    "completely unrelated marine biology and ocean currents"]})
        mask,report=cross_overlap(df,other)
        self.assertEqual(mask.tolist(),[True,True,False])
        self.assertEqual(report["exact_or_marker_normalized_removed"],2)

    def test_metrics_and_abstention(self):
        y=np.array([0,1,0,1])
        p=np.array([.1,.9,.49,.51])
        m=metrics(y,p,42)
        self.assertEqual(m["accuracy"],1)
        self.assertEqual(m["confusion_matrix"],[[2,0],[0,2]])
        self.assertEqual(selective(y,p,.8)["coverage"],.5)
        self.assertIsNone(selective(y,p,.99)["selective_accuracy"])
        self.assertGreaterEqual(choose_threshold(p),.5)

    def test_claims_require_real_schema_and_balanced_count(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"train.json"
            p.write_text(json.dumps([{"claim":"synthetic test only","label":"Supported","claim_date":"2020-01-01",
                                      "fact_checking_article":"https://example.invalid/fixture",
                                      "questions":[{"answers":[{"source_url":"https://example.invalid/evidence"}]}]}]))
            with self.assertRaisesRegex(ValueError,"Not enough"):
                load_averitec([p])

    def test_manifest_hash_check(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            fixture().to_csv(p/"isot.csv",index=False)
            with self.assertRaisesRegex(Blocked,"hash mismatch"):
                load_prepared(p,{"isot":{"prepared_sha256":"invalid"}},"isot")

    def test_full_runner_mechanics(self):
        df=fixture()
        args=SimpleNamespace(models=["lr","svm","ensemble"],epochs=1,transformer_revision=None)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/"test-run"
            report=evaluate_protocol(df,{},"random",42,args,out)
            self.assertEqual(set(report["models"]),set(args.models))
            self.assertEqual(sum(report["split_sizes"].values()),len(df))
            self.assertTrue((out/"errors.csv").exists())
            self.assertEqual(len(pd.read_csv(out/"predictions.csv")),len(args.models)*report["split_sizes"]["test"])
            self.assertIn("selected_on_validation",json.loads((out/"metrics.json").read_text()))


if __name__=="__main__":
    unittest.main()
