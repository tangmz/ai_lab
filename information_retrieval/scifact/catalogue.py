"""Build versioned SciFact joins and verify the frozen standard RRF order."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZipFile

from ..retrieval_evaluation.evaluate import load, SHA, URL
from ..retrieval_evaluation.metrics import measure
from ..hybrid_search.rrf import fuse

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "hybrid_search"
OUT = ROOT / "v1"
DEPTHS = (5, 10, 20, 50, 100)
EXPECTED = [233, 248, 264, 282, 287]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":"))+"\n").encode("utf8"))


def verified():
    path = Path(os.getenv("SCIFACT", Path(tempfile.gettempdir())/"scifact03.zip"))
    docs, claims, splits = load(path)
    labels = splits["test"]
    with ZipFile(path) as z:
        source = [json.loads(line) for line in z.read("scifact/corpus.jsonl").splitlines()]
    assert len(source) == len(docs) == 5183
    papers = {r["_id"]:dict(title=r["title"], abstract=r["text"]) for r in source}
    assert all(p["title"]+" "+p["abstract"] == docs[d] for d,p in papers.items())
    candidates = json.loads(gzip.decompress((SOURCE/"research/candidates.json.gz").read_bytes()))
    directory = read(SOURCE/"results/index.json")
    old = read(SOURCE/"results/per_query.json")
    keys = read(SOURCE/"results/summary.json")["metrics"]
    assert candidates.keys() == directory.keys() == old.keys() == labels.keys()
    assert len(labels) == 300 and sum(map(len,labels.values())) == 339
    ranks = {}
    for file in sorted(set(directory.values())):
        for q,row in read(SOURCE/"results"/file).items():
            assert directory[q] == file and claims[q] == row["claim"]
            assert labels[q].keys() == {v["id"] for v in row["relevant"]} == set(candidates[q]["relevant"])
            for s in "AB":
                full = candidates[q][s]
                assert len(full) == len(set(full)) == 500 and set(full) <= papers.keys()
                assert full[:100] == row[s]
            ranks[q] = [d for d,_,_ in fuse([row["A"],row["B"]], k=60,depth=100,limit=100)]
            assert len(set(ranks[q])) == 100
            for k in (1,3,5,10,100):
                for name,v in measure(ranks[q], labels[q], k).items():
                    field = f"{name}@{k}"
                    if field in keys:
                        assert abs(v-old[q]["metrics"]["C"][keys.index(field)]) < 1e-12
    assert ranks.keys() == labels.keys()
    coverage = [sum(bool(set(ranks[q][:n]) & labels[q].keys()) for q in labels) for n in DEPTHS]
    assert coverage == EXPECTED, coverage
    pairs = [sum(len(labels[q].keys() & pool(q)) for q in labels) for pool in
             (lambda q: set(candidates[q]["A"][:100]+candidates[q]["B"][:100]),lambda q:set(ranks[q]))]
    assert pairs == [330,324]
    print("Verified", coverage, pairs, flush=True)
    return papers, {q:dict(claim=claims[q], relevant=sorted(labels[q])) for q in sorted(labels)}, ranks


def main():
    papers, claims, ranks = verified()
    index = {}
    dump(OUT/"titles.json",{d:p["title"] for d,p in papers.items()})
    for i in range(0,len(papers),100):
        file = f"papers/{i//100:02}.json"
        ids = sorted(papers)[i:i+100]
        dump(OUT/file,{d:papers[d] for d in ids})
        index.update(dict.fromkeys(ids,file))
    dump(OUT/"claims.json",claims)
    dump(OUT/"index.json",index)
    dump(OUT/"manifest.json",dict(version=1, archive=URL, sha256=SHA, split="test",
         documents=len(papers),queries=len(claims),positive_pairs=339,licence="CC BY-SA 4.0",
         files={p.relative_to(OUT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(OUT.rglob("*.json")) if p.name != "manifest.json"}))
    for q in ["1280","1024"]:
        print(claims[q], [papers[d]["title"] for d in claims[q]["relevant"]])


if __name__ == "__main__":
    main()
