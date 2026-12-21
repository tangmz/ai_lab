import gzip
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
from information_retrieval.hybrid_search.rrf import fuse


def read(name):
    return json.loads((ROOT/"results"/(name+".json")).read_text())


class Fusion(unittest.TestCase):
    def test_hand(self):
        rows = fuse([["x","y"],["z","y"]])
        self.assertEqual(rows[0],("y",2/62,[1/62,1/62]))
        self.assertEqual(rows[1],("x",1/61,[1/61,0.]))

    def test_empty(self):
        self.assertEqual(fuse([[],[]]),[])
        self.assertEqual(fuse([[],["a"]])[0][2],[0.,1/61])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            fuse([["x","x"]],depth=1)

    def test_invalid(self):
        for k in [-1,1.2,True,None]:
            with self.assertRaises(ValueError):
                fuse([["x"]],k=k)
        for rankings in [[],["x"],[[1]],[[""]]]:
            with self.assertRaises(ValueError):
                fuse(rankings)
        for option in [{"limit":0},{"depth":-2}]:
            with self.assertRaises(ValueError):
                fuse([[]],**option)

    def test_weights(self):
        for w in [[],[1],[0,0],[1,-1],[math.inf,1],[1,math.nan],[False,1]]:
            with self.assertRaises(ValueError):
                fuse([[],[]],weights=w)

    def test_endpoints(self):
        lists=[["a","b"],["c","d"]]
        for i in (0,1):
            self.assertEqual([r[0] for r in fuse(lists,weights=[1-i,i])],lists[i])

    def test_ties(self):
        for order in [[["2"],["10"]],[["10"],["2"]]]:
            self.assertEqual(fuse(order,limit=1)[0][0],"10")

    def test_window(self):
        self.assertEqual(len(fuse([["a","x"],["b","x"]],depth=1)),2)
        self.assertEqual(fuse([["a","x"],["b","x"]],limit=1)[0][0],"x")

    def test_many(self):
        self.assertEqual(fuse([["a"],["a"],["a"]],k=0)[0],("a",3.,[1.,1.,1.]))


class Evidence(unittest.TestCase):
    def test_regression(self):
        s=read("summary")["systems"]
        self.assertAlmostEqual(s["A"]["ndcg@10"],.6604641499925745)
        self.assertAlmostEqual(s["B"]["ndcg@10"],.64508,places=5)
        self.assertEqual(read("grid")["100"]["60"],s["C"])
        for k,name in [("0.0","B"),("0.5","C"),("1.0","A")]:
            self.assertEqual(read("weights")[k],s[name])

    def test_independent_ranking(self):
        import numpy as np
        payload=json.loads(gzip.decompress((ROOT/"research/candidates.json.gz").read_bytes()))
        per=read("per_query")
        self.assertEqual(len(payload),300)
        scores=[]
        for q,record in payload.items():
            positions=[{d:i for i,d in enumerate(record[s][:100],1)} for s in "AB"]
            def score(d):
                return sum(1/(60+r[d]) for r in positions if d in r)
            union=set(positions[0])|set(positions[1])
            order=sorted(union,key=lambda d:(-score(d),d))[:100]
            self.assertEqual(order,[r[0] for r in fuse([record["A"],record["B"]])])
            rel=set(record["relevant"])
            gain=sum(1/math.log2(i+2) for i,d in enumerate(order[:10]) if d in rel)
            ideal=sum(1/math.log2(i+2) for i in range(min(10,len(rel))))
            self.assertAlmostEqual(gain/ideal,per[q]["metrics"]["C"][-1])
            scores.append(gain/ideal)
        self.assertAlmostEqual(np.mean(scores),read("summary")["systems"]["C"]["ndcg@10"])

    def test_web(self):
        index=read("index")
        self.assertEqual(len(index),300)
        for f in set(index.values()):
            for q,row in read(f[:-5]).items():
                self.assertEqual(index[q],f)
                order=fuse([row["A"],row["B"]])
                for item in row["relevant"]:
                    rank=item["ranks"][2]
                    if rank:
                        self.assertEqual(order[rank-1],(item["id"],item["score"],item["parts"]))
        for name in ("groups","cases","coverage","paired"):
            self.assertTrue(read(name))
