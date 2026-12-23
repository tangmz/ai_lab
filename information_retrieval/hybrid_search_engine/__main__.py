"""Command line entry point."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from . import SearchEngine, dump

parser = argparse.ArgumentParser()
parser.add_argument("action", choices=["build", "search"])
parser.add_argument("directory")
parser.add_argument("query", nargs="?")
parser.add_argument("--device", choices=["cpu", "cuda"])
parser.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
parser.add_argument("--source", type=int, default=100)
parser.add_argument("--pool", type=int, default=100)
parser.add_argument("--rerank", type=int)
parser.add_argument("-k", type=int, default=5)
args = parser.parse_args()
if args.action == "build":
    data = SearchEngine.build(args.directory, args.device)
    dump(Path(args.directory) / "indexing.json", data)
else:
    engine = SearchEngine.load(args.directory, args.device)
    data = [
        asdict(r)
        for r in engine.search(
            args.query,
            args.method,
            args.rerank is not None,
            args.pool,
            args.k,
            args.source,
            args.rerank,
        )
    ]
print(json.dumps(data, indent=2, ensure_ascii=False))
