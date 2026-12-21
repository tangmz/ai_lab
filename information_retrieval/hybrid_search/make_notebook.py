"""Create the offline teaching notebook from the observed website fixtures."""
import base64
import json
from pathlib import Path
import textwrap
import zlib

import nbformat as nb
from nbclient import NotebookClient

root = Path(__file__).resolve().parent


def read(name):
    return json.loads((root/"results"/(name+".json")).read_text(encoding="utf8"))


def main():
    names = ["summary","groups","cases","grid","weights","coverage","paired"]
    data = {key:read(key) for key in names}
    data["queries"] = {}
    for shard in sorted(set(read("index").values())):
        for q,row in read(shard[:-5]).items():
            data["queries"][q] = dict(A=row["A"], B=row["B"], rel=[d["id"] for d in row["relevant"]])
    payload = base64.b64encode(zlib.compress(json.dumps(data,separators=(",",":")).encode(),9)).decode()
    source = (root/"lesson.md").read_text(encoding="utf8")
    source = source.replace("RRF_SOURCE",(root/"rrf.py").read_text(encoding="utf8").strip())
    source = source.replace("PAYLOAD","\n".join("    "+repr(s) for s in textwrap.wrap(payload,90)))
    lines = []
    for key, label in [("A","BM25"),("B","MiniLM")]:
        pair = data["paired"]["comparisons"][key]
        lo,hi = pair["adjusted"]
        delta = pair["delta"]["ndcg@10"]
        meaning = "includes zero" if lo <= 0 <= hi else "lies above zero" if lo>0 else "lies below zero"
        lines.append(f"Against {label}, the mean change was {delta:+.5f}. The adjusted interval [{lo:+.5f}, {hi:+.5f}] {meaning}.")
    lines.append("Choose a minimum worthwhile gain before using the result to justify a second retrieval service. Check a fresh sample before adopting any exploratory configuration.")
    source=source.replace("INTERPRETATION","\n\n".join(lines))
    doc=nb.v4.new_notebook(metadata={"kernelspec":dict(name="python3",display_name="Python 3",language="python")})
    for i,block in enumerate(source.split("\n@@\n")):
        cell=(nb.v4.new_code_cell if i%2 else nb.v4.new_markdown_cell)(block.strip())
        if "base64.b64decode" in block:
            cell.metadata["jupyter"]={"source_hidden":True}
        doc.cells.append(cell)
    NotebookClient(doc,kernel_name="python3",timeout=120,record_timing=False).execute()
    nb.validate(doc)
    outputs=[o for c in doc.cells for o in c.get("outputs",[])]
    assert sum("image/png" in o.get("data",{}) for o in outputs)==9
    nb.write(doc,root/"hybrid_search.ipynb")


if __name__=="__main__":
    main()
