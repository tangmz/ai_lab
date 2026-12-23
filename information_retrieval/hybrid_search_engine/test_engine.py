import os
import sys
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from information_retrieval.hybrid_search_engine import (
    SearchEngine,
    dump,
    read,
    digest,
    FORMAT,
)
from information_retrieval.hybrid_search_engine.report import (
    OUT,
    ROOT,
    rankings,
    metrics,
)
from information_retrieval.retrieval_evaluation.metrics import macro


class Engine(unittest.TestCase):
    def setUp(self):
        self.e = SearchEngine("cpu")
        self.e.ids = ["z", "a", "b"]
        self.e.papers = {d: [d, ""] for d in self.e.ids}
        self.e.penalty = dict.fromkeys(self.e.ids, 1.0)
        self.e.postings = {"coffee": [("z", 1)]}
        self.e.matrix = np.array([[0.0, 1.0], [1.0, 0.0], [0.8, 0.6]])

    def test_bad_requests(self):
        for args in [
            dict(query=" "),
            dict(query="q", method="x"),
            dict(query="q", top_k=0),
            dict(query="q", rerank_depth=4),
            dict(query="q", source_depth=1),
        ]:
            with self.assertRaises(ValueError):
                self.e.search(candidate_depth=3, **args)

    def test_lazy_and_ties(self):
        rows = self.e.search(
            "coffee", "bm25", source_depth=3, candidate_depth=3, top_k=3
        )
        self.assertEqual([x.id for x in rows], ["z", "a", "b"])
        self.assertFalse(self.e.models)

    def test_stable_prefix(self):
        with patch.object(
            self.e, "infer", side_effect=[np.array([[1.0, 0.0]]), [1.0, 1.0]]
        ):
            rows = self.e.search("coffee", "hybrid", True, 3, 3, 3, 2)
        self.assertEqual([r.original for r in rows], [1, 2, 3])
        self.assertIsNone(rows[-1].logit)
        self.assertEqual(rows[0].contributions, (1 / 62, 1 / 61))

    def test_index_version(self):
        with tempfile.TemporaryDirectory() as folder:
            dump(Path(folder) / "manifest.json", dict(format=FORMAT[:-1]))
            with self.assertRaises(ValueError):
                SearchEngine.load(folder)

    @unittest.skipUnless(os.getenv("INDEX07"), "set INDEX07 to a built index")
    def test_unseen(self):
        e = SearchEngine.load(os.environ["INDEX07"], "cpu")
        q = "Can irregular sleep schedules affect memory consolidation?"
        rows = e.search(q, rerank=True, rerank_depth=3)
        self.assertEqual(len({r.id for r in rows}), 5)
        self.assertEqual([r.original for r in rows[3:]], [4, 5])
        self.assertEqual(e.search(q)[0].id, next(x.id for x in rows if x.original == 1))

    def test_api(self):
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("Install requirements-api.txt")
        from information_retrieval.hybrid_search_engine import api

        with patch.object(api, "engine", self.e):
            client = TestClient(api.app)
            path = "/search?query=coffee&method=bm25&candidate_depth=3&source_depth=3"
            self.assertEqual(client.get(path + "&top_k=1").json()[0]["id"], "z")
            self.assertEqual(client.get(path + "&top_k=4").status_code, 422)


class Evidence(unittest.TestCase):
    def test_integrity(self):
        for name, value in read(OUT / "checksums.json").items():
            self.assertEqual(digest(OUT / name), value)
        perf = read(OUT / "performance.json")
        self.assertEqual(len(perf["samples"]), 60)
        for k, v in perf["ms"].items():
            np.testing.assert_allclose(
                v["total"],
                np.percentile([r[k]["total"] for _, r in perf["samples"]], [50, 95]),
            )

    def test_quality(self):
        claims = read(ROOT.parent / "scifact/v1/claims.json")
        data = {q: r for f in OUT.glob("queries_*.json") for q, r in read(f).items()}
        self.assertEqual(data.keys(), claims.keys())
        summary = read(OUT / "summary.json")
        rows = {k: [] for k in summary["metrics"]}
        for q, r in data.items():
            rel = dict.fromkeys(claims[q]["relevant"], 1)
            for k, order in rankings(r).items():
                rows[k].append(metrics(order, rel))
        for k, v in rows.items():
            self.assertEqual(macro(v), summary["metrics"][k])
        np.testing.assert_allclose(
            [macro(rows[k])["ndcg10"] for k in ("bm25", "dense", "hybrid", "100")],
            [0.66046, 0.64508, 0.6826104962391715, 0.6894169982797572],
            atol=5e-6,
        )
        self.assertEqual(
            [
                sum(r["hit5"] for r in rows[k])
                for k in ("hybrid", "10", "20", "50", "100")
            ],
            [233, 235, 228, 229, 229],
        )
        self.assertEqual(list(summary["coverage"].values()), [233, 248, 264, 282, 287])
        cases = read(OUT / "cases.json")
        self.assertEqual(
            [len(cases[k]) for k in ("win", "tie", "loss", "rescue", "drop")],
            [57, 188, 55, 13, 17],
        )
        self.assertEqual(len(read(OUT / "failures.json")), 13)
