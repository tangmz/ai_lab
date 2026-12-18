"""Fast regression checks on the published evidence, with no model download."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from information_retrieval.retrieval_benchmark.analysis import KEYS, PRIMARY, features
from information_retrieval.retrieval_benchmark.benchmark import index, lexical, top
from information_retrieval.retrieval_benchmark.encode_corpus import windows
from information_retrieval.retrieval_evaluation.evaluate import read, retrieve
from information_retrieval.retrieval_evaluation.metrics import measure


def fixture(name):
    return json.loads((ROOT/"results"/(name+".json")).read_text())


class Mechanics(unittest.TestCase):
    def test_boundary(self):
        for n, count in [(254, 1), (255, 2), (460, 2), (461, 3)]:
            parts = list(windows(list(range(n))))
            self.assertEqual(len(parts), count)
            self.assertEqual(parts[0]+[x for row in parts[1:] for x in row[48:]], list(range(n)))
            self.assertTrue(all(len(r) <= 254 for r in parts))

    def test_ties(self):
        ids = ["9","12","1"]
        self.assertEqual(top(np.array([1.,1.,0.]), ids, np.argsort(np.argsort(ids))),
                         ["12","9","1"])

    def test_bm25(self):
        docs = {"5":"Coffee Belfast", "20":"COFFEE coffee", "1":"Tea"}
        for query in ["coffee", "Coffee coffee!", "no match"]:
            self.assertEqual(lexical(index(docs), query), retrieve(docs, {"q":query})["q"])

    def test_cosine_and_max(self):
        x = np.array([[3.,4.],[0.,1.],[-1.,0.]])
        sim = (x/np.linalg.norm(x,axis=1,keepdims=True)) @ np.array([1.,0.])
        np.testing.assert_allclose(np.maximum.reduceat(sim, [0,2]), [.6,-1])

    def test_flags(self):
        from collections import Counter
        info = features("IL6 is not DNA", ["x"], {"x":{"il6"}}, Counter(il6=1), {"x":257}, 6)
        for flag in ["any_long","exact_identifier","rare","negation","abbreviation","low_overlap"]:
            self.assertIn(flag, info["groups"])


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.per = fixture("per_query_metrics")
        cls.summary = fixture("benchmark_summary")
        cls.j = KEYS.index(PRIMARY)

    def test_baseline(self):
        old = read("results/scifact_per_query.json")
        self.assertEqual(self.per.keys(), old.keys())
        for q, row in self.per.items():
            self.assertEqual(row["metrics"]["A"], [old[q]["metrics"][k] for k in KEYS])

    def test_scores(self):
        for s in "ABCD":
            actual = []
            for row in self.per.values():
                ids = [f"x{i}" for i in range(100)]
                for d, i in row["hits"][s].items():
                    ids[i-1] = d
                labels = dict.fromkeys(row["relevant_lengths"], 1)
                scores = {f"{key}@{k}": v for k in [1,3,5,10,100]
                          for key,v in measure(ids, labels, k).items()}
                actual.append([scores[key] for key in KEYS])
                self.assertEqual(actual[-1], row["metrics"][s])
            np.testing.assert_allclose(np.mean(actual,axis=0),
                [self.summary["systems"][s][k] for k in KEYS], atol=1e-12, rtol=0)

    def test_bootstrap(self):
        rng = np.random.default_rng(42)
        ix = rng.integers(300, size=(10000,300))
        for pair, result in fixture("paired_bootstrap")["comparisons"].items():
            a,b = pair.split("-")
            delta = np.array([self.per[q]["metrics"][a][self.j]-self.per[q]["metrics"][b][self.j]
                              for q in sorted(self.per)])
            self.assertAlmostEqual(delta.mean(), result[PRIMARY]["delta"])
            np.testing.assert_allclose(np.quantile(delta[ix].mean(axis=1), [.025,.975]),
                                       result[PRIMARY]["interval"], atol=1e-12, rtol=0)

    def test_complementarity(self):
        c = fixture("complementarity")
        for key in ("common","jaccard","oracle"):
            self.assertAlmostEqual(c[key], np.mean([v[key] for v in self.per.values()]))
        for v in self.per.values():
            self.assertEqual(v["oracle"], max(v["metrics"][s][self.j] for s in "AB"))
            self.assertAlmostEqual(v["jaccard"], v["common"]/(20-v["common"]))
        for label, case in fixture("case_studies").items():
            self.assertEqual(self.per[case["query_id"]]["outcome"], label)

    def test_tokens(self):
        t = fixture("token_analysis")
        self.assertEqual(sum(t["histogram"].values()), 5183)
        self.assertEqual(sum(n for k,n in t["histogram"].items() if int(k)>256), t["long"])
        self.assertEqual(sum(int(k)*n for k,n in t["chunk_counts"].items()), t["chunks"])
        self.assertEqual(sum(x>256 for r in self.per.values()
                             for x in r["relevant_lengths"].values()), t["long_pairs"])

    def test_validation(self):
        p = fixture("performance")
        for s in "BD":
            self.assertLess(p["systems"][s]["max_cosine_error"], 1e-5)
        self.assertLess(p["preparation"]["encoder_max_error"], 1e-5)
