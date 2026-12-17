import unittest
from math import log2

from metrics import bootstrap, dcg, evaluate, macro, measure, ordered


class Metrics(unittest.TestCase):
    def test_hand_calculation(self):
        row = measure(["x", "a", "b"], {"a": 2, "b": 3}, 3, gain="exponential")
        self.assertEqual(row["precision"], 2/3)
        self.assertEqual(row["recall"], 1)
        self.assertEqual(row["hit"], 1)
        self.assertEqual(row["rr"], .5)
        self.assertAlmostEqual(row["ap"], 7/12)
        self.assertAlmostEqual(row["ndcg"], (3/log2(3)+3.5)/(7+3/log2(3)))

    def test_short_and_missing(self):
        self.assertEqual(measure(["a"], {"a": 1}, 5)["precision"], .2)
        for ids, labels in [([], {"a": 1}), (["u"], {}), (["u"], {"a": 1})]:
            self.assertFalse(any(measure(ids, labels, 1).values()))

    def test_duplicate_even_outside_cutoff(self):
        with self.assertRaises(ValueError):
            measure(["a", "a"], {}, 1)

    def test_inputs(self):
        for opt in [dict(gain="bad"), dict(threshold=0), dict(denominator="bad")]:
            with self.assertRaises(ValueError):
                measure([], {}, 2, **opt)
        for k in [0, True, 1.2]:
            with self.assertRaises(ValueError):
                measure([], {}, k)
        with self.assertRaises(ValueError):
            measure([], {"a": -1}, 1)
        with self.assertRaises(ValueError):
            evaluate({}, {"q": {}})

    def test_threshold(self):
        row = measure(["a"], {"a": 1}, 1, threshold=2)
        self.assertEqual(row["hit"], 0)
        self.assertEqual(row["ndcg"], 1)
        self.assertEqual(dcg([3]), 3)
        self.assertEqual(dcg([3], "exponential"), 7)

    def test_capped(self):
        args = (["a", "b"], {"a": 1, "b": 1}, 1)
        self.assertEqual(measure(*args)["ap"], .5)
        self.assertEqual(measure(*args, denominator="capped")["ap"], 1.)

    def test_ties(self):
        self.assertEqual(ordered({"2": 1, "10": 1}), ["10", "2"])
        with self.assertRaises(ValueError):
            ordered({"a": float("nan")})

    def test_macro(self):
        rows = evaluate({"q": ["a"], "r": []}, {"q": {"a": 1}, "r": {}}, [1])
        self.assertEqual(macro(list(rows.values()))["rr@1"], .5)

    def test_paired(self):
        a = {"x": {"rr": .5}, "y": {"rr": 1.}}
        b = {"y": {"rr": .5}, "x": {"rr": 0.}}
        self.assertEqual(bootstrap(a, b, samples=100)["rr"], [.5, .5])
        with self.assertRaises(ValueError):
            bootstrap(a, {})
