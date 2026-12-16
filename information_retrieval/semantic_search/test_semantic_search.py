import json
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np

from semantic_search import DOCUMENTS, FIXTURE, QUERIES, encode, load_model, similarities


class Lesson(unittest.TestCase):
    def test_inputs(self):
        self.assertEqual(DOCUMENTS, ["Belfast coffee",
                                     "Coffee shops serving coffee near Belfast Central Station",
                                     "Belfast walking tours", "Tea and cakes"])
        self.assertEqual(QUERIES, ["espresso", "Belfast coffee", "train station",
                                   "walking tour", "flat white", "tea"])

    def test_notebook_inputs(self):
        path = Path(__file__).with_name("semantic_search.ipynb")
        cells = json.loads(path.read_text(encoding="utf8"))["cells"]
        code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        fixture = code[0].split("fixture = ", 1)[1]
        self.assertEqual(json.JSONDecoder().raw_decode(fixture)[0], FIXTURE)
        baseline = (path.parent.parent / "bm25/bm25.py").read_text(encoding="utf8")
        self.assertTrue(code[1].startswith(baseline.split("if __name__")[0].strip()))

    def test_wrong_width(self):
        model = Mock()
        model.encode.return_value = np.zeros((1, 383))
        with self.assertRaises(ValueError):
            encode(model, ["coffee"])

    def test_orientation(self):
        model = Mock()
        eye = np.eye(384)
        model.encode.return_value = eye[[0, 1, 2, 1, 0]]
        actual = similarities(model, ["b", "a"], ["a", "b", "c"])
        np.testing.assert_array_equal(actual, [[0, 1, 0], [1, 0, 0]])


class ModelParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()
        cls.scores = similarities(cls.model)

    def test_unit_vectors(self):
        vectors = encode(self.model, DOCUMENTS + QUERIES)
        self.assertEqual(vectors.shape, (10, 384))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6, rtol=0)

    def test_all_website_scores(self):
        expected = np.array(FIXTURE["scores"])
        self.assertEqual(self.scores.shape, (6, 4))
        np.testing.assert_allclose(self.scores, expected, atol=1e-5, rtol=0, equal_nan=False)
        np.testing.assert_array_equal((-self.scores).argsort(), (-expected).argsort())

    def test_expansion_is_separate(self):
        extra = similarities(self.model, ["flat white coffee"])
        self.assertEqual((-self.scores[4]).argsort().tolist(), [0, 3, 2, 1])
        self.assertEqual((-extra[0]).argsort().tolist(), [0, 1, 3, 2])
        self.assertEqual(len(QUERIES), 6)
