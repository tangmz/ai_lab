"""Compare the actual portfolio ranker with Python. Requires Node 24+."""
import json
import math
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "information_retrieval/bm25"))
from bm25 import DOCUMENTS, search

module = root.parent / "MingZeTangHero/src/app/lab/information-retrieval/bm25/rank.ts"
cases = [
    [query, docs, k, b]
    for docs in (DOCUMENTS, [], ["", "a a", "A", "a", "12 café"])
    for query in ("Belfast coffee", "COFFEE, coffee!", "", "missing", "a 12 café")
    for k in (0, 1.2, 2)
    for b in (0, 0.25, 0.75, 1)
]
js = """
import {readFileSync} from 'node:fs';
const {rank} = await import(process.argv[1]);
console.log(JSON.stringify(JSON.parse(readFileSync(0,'utf8')).map(args=>rank(...args))));
"""
output = subprocess.check_output(
    ["node", "--input-type=module", "-e", js, module.as_uri()],
    input=json.dumps(cases), text=True, encoding="utf8",
)
for case, rows in zip(cases, json.loads(output), strict=True):
    for (score, index), row in zip(search(*case), rows, strict=True):
        if index != row["i"] or not math.isclose(score, row["score"], rel_tol=1e-12):
            raise AssertionError((case, score, index, row))
print(f"{len(cases)} matching rankings and scores")
