import unittest
from bm25 import search


class Ranking(unittest.TestCase):
    def test_length(self):
        self.assertEqual(search("Belfast coffee")[0][1], 0)
        self.assertEqual(search("Belfast coffee", b=0)[0][1], 1)

    def test_tokens(self):
        self.assertEqual(search("COFFEE, coffee!"), search("coffee"))

    def test_empty(self):
        self.assertEqual(search("", ["", ""]), [(0, 0), (0, 1)])
        self.assertEqual(search("tea", []), [])

    def test_saturation(self):
        self.assertEqual(search("coffee", k1=0)[0][0], search("coffee", k1=0)[1][0])
