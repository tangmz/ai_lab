import json
import math
from pathlib import Path
import unittest

from bm25 import search


class WorkedExample(unittest.TestCase):
    def test_crossover(self):
        # Bracket the crossing shown on the notebook plot.
        for b, winner in [(0.32575, 1), (0.32577, 0)]:
            with self.subTest(b=b):
                self.assertEqual(search("Belfast coffee", b=b)[0][1], winner)

    def test_scores(self):
        for (score, index), expected in zip(search("Belfast coffee"),
                                           [1.3198, 0.9970, 0.3973, 0], strict=True):
            self.assertAlmostEqual(score, expected, places=4)

    def test_document_frequency(self):
        self.assertAlmostEqual(search("a", ["a a", "b"], k1=0)[0][0], math.log(2))

    def test_notebook_source(self):
        path = Path(__file__).with_name("bm25.ipynb")
        cells = json.loads(path.read_text(encoding="utf8"))["cells"]
        source = path.with_suffix(".py").read_text(encoding="utf8").split("if __name__")[0]
        data, function = source.split("def search")
        code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        self.assertTrue(any(cell.startswith(data.strip()) for cell in code))
        self.assertIn("def search" + function.rstrip(), code)
