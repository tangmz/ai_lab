import hashlib
import sys
from pathlib import Path
import unittest
import numpy as np
import pytrec_eval

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from information_retrieval.cross_encoder_reranking.evaluate import OUT, rerank
from information_retrieval.scifact.catalogue import OUT as CAT, read, verified, DEPTHS, EXPECTED


class Ordering(unittest.TestCase):
    def test_equal_scores(self):
        self.assertEqual(rerank(["z","a"],[0,0],2),["z","a"])

    def test_tail(self):
        self.assertEqual(rerank(["x","y","z"],[0,1,9],2),["y","x","z"])

    def test_invalid(self):
        for scores in ([1],[1,float("nan")]):
            with self.assertRaises(ValueError):
                rerank(["x","y"],scores,2)
        with self.assertRaises(ValueError):
            rerank(["x","x"],[1,2],2)


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.papers,cls.claims,cls.order = verified()
        cls.scores=read(OUT/"logits.json")
        cls.summary=read(OUT/"summary.json")
        cls.rows={}
        for file in OUT.glob("queries_*.json"):
            cls.rows.update(read(file))

    def test_catalogue(self):
        self.assertEqual(self.claims,read(CAT/"claims.json"))
        self.assertEqual({d:p["title"] for d,p in self.papers.items()},read(CAT/"titles.json"))
        index=read(CAT/"index.json")
        self.assertEqual(index.keys(),self.papers.keys())
        for file,digest in read(CAT/"manifest.json")["files"].items():
            if not (CAT/file).exists() and file.startswith("papers/"):
                continue
            self.assertEqual(hashlib.sha256((CAT/file).read_bytes()).hexdigest(),digest)

    def test_coverage(self):
        for n,count in zip(DEPTHS,EXPECTED):
            self.assertEqual(self.summary["depths"][str(n)]["counts"]["claims"],count)

    def test_reference(self):
        labels={q:dict.fromkeys(row["relevant"],1) for q,row in self.claims.items()}
        ref=pytrec_eval.RelevanceEvaluator(labels,{"ndcg_cut.5,10","P.5","recip_rank"})
        for n in DEPTHS:
            runs={}
            for q,ids in self.order.items():
                self.assertEqual(self.rows[q]["order"],ids)
                new=rerank(ids,self.scores[q],n)
                self.assertEqual(set(new[:n]),set(ids[:n]))
                runs[q]={d:float(100-i) for i,d in enumerate(new[:10])}
            for q,values in ref.evaluate(runs).items():
                row=self.rows[q]["depths"][str(n)]
                for key,col in [("ndcg@10","ndcg_cut_10"),("ndcg@5","ndcg_cut_5"),
                                ("precision@5","P_5"),("rr@10","recip_rank")]:
                    self.assertAlmostEqual(row["metrics"][key],values[col],places=12)
                self.assertLessEqual(row["metrics"]["ndcg@10"],row["oracle"]+1e-12)

    def test_bootstrap(self):
        diff=np.array([self.rows[q]["depths"]["100"]["delta"] for q in sorted(self.rows)])
        ix=np.random.default_rng(42).integers(300,size=(10000,300))
        np.testing.assert_allclose(np.quantile(diff[ix].mean(axis=1),[.025,.975]),
            self.summary["depths"]["100"]["ci"]["ndcg@10"],rtol=0,atol=1e-12)

    def test_timings(self):
        perf=read(OUT/"performance.json")
        self.assertEqual(len(perf["observations_ms"]),30)
        self.assertLess(perf["single_max_error"],.001)
        self.assertEqual(len(self.scores),300)
        self.assertTrue(all(len(row)==100 for row in self.scores.values()))
