import unittest
import tempfile
from pathlib import Path

import pytrec_eval

from evaluate import belfast, load, read, retrieve
from metrics import evaluate, measure


class Experiments(unittest.TestCase):
    def test_fixture(self):
        self.assertEqual(belfast(), read("results/belfast_metrics.json"))
        data = read("data/belfast_judgements.json")
        docs = data["documents"]
        self.assertEqual(list(docs.values())[:4], read("../semantic_search/data/scores.json")["documents"])
        for q in data["queries"].values():
            self.assertEqual(q["grades"].keys(), docs.keys())
            self.assertEqual(q["reasons"].keys(), docs.keys())
        cases = read("data/example_rankings.json")["cases"]
        self.assertEqual(len(cases), len(belfast()))
        for case in cases:
            self.assertLessEqual(set(case["ranking"]), docs.keys())

    def test_postings(self):
        docs = read("data/belfast_judgements.json")["documents"]
        self.assertEqual(retrieve(docs, {"q": "UnseenTerm"})["q"], sorted(docs))
        self.assertEqual(retrieve(docs, {"q": "espresso espresso"}),
                         retrieve(docs, {"q": "ESPRESSO!"}))

    def test_graded_reference(self):
        grades = read("data/belfast_judgements.json")["queries"]["espresso"]["grades"]
        ids = ["D1", "D5", "D6"]
        for gain in ["linear", "exponential"]:
            labels = {d: g if gain == "linear" else 2**g-1 for d, g in grades.items()}
            ref = pytrec_eval.RelevanceEvaluator({"q": labels}, {"ndcg_cut.3"})
            score = ref.evaluate({"q": dict(zip(ids, [3., 2., 1.]))})["q"]
            self.assertAlmostEqual(score["ndcg_cut_3"], measure(ids, grades, 3, gain=gain)["ndcg"])

    def test_scifact_reference(self):
        docs, queries, splits = load(Path(tempfile.gettempdir())/"scifact03.zip")
        labels = splits["test"]
        rankings = retrieve(docs, {q: queries[q] for q in labels})
        rows = evaluate(rankings, labels)
        saved = read("results/scifact_per_query.json")
        self.assertEqual(rows, {q: v["metrics"] for q, v in saved.items()})
        errors = []
        for k in (1, 3, 5, 10, 100):
            # Distinct surrogate scores preserve our chosen document tie order.
            runs = {q: {d: float(k-i) for i, d in enumerate(ids[:k])}
                    for q, ids in rankings.items()}
            names = {"precision": f"P_{k}", "recall": f"recall_{k}", "rr": "recip_rank",
                     "ap": "map", "ndcg": f"ndcg_cut_{k}"}
            ref = pytrec_eval.RelevanceEvaluator(labels, {f"P.{k}", f"recall.{k}",
                                                         "recip_rank", "map", f"ndcg_cut.{k}"})
            for q, row in ref.evaluate(runs).items():
                for name, key in names.items():
                    errors.append(abs(row[key]-rows[q][f"{name}@{k}"]))
                self.assertEqual(int(row["recip_rank"] > 0), rows[q][f"hit@{k}"])
        self.assertEqual(len(errors), 7500)
        print("Maximum absolute trec_eval difference:", max(errors))
        self.assertLess(max(errors), 1e-12)
