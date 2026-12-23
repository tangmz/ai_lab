"""Build the portable notebook from saved model outputs."""
import base64
import json
import textwrap
import zlib
import nbformat as nb
from nbclient import NotebookClient
from ..scifact.catalogue import OUT as CAT, read
from .evaluate import OUT

root = OUT.parent
claims = read(CAT/"claims.json")
logits = read(OUT/"logits.json")
records = {}
for path in OUT.glob("queries_*.json"):
    records.update(read(path))
rows = []
for q in sorted(claims):
    order = records[q]["order"]
    rows.append([[order.index(d) if d in order else 100 for d in claims[q]["relevant"]],logits[q]])
cases = read(OUT/"cases.json")
payload = dict(rows=rows,summary=read(OUT/"summary.json"),cases=cases,
               latency=read(OUT/"performance.json")["latency_ms"])
packed = base64.b64encode(zlib.compress(json.dumps(payload).encode(),9)).decode()
case = cases["rescue"]
paper = next(p for p in case["papers"] if p["judged"] and (p["after"] or 101)<=5)
intro = (f'Consider this claim from SciFact.\n\n> {case["claim"]}\n\n'
         f'The paper *{paper["title"]}* is judged evidence. It starts at position {paper["before"]}. '
         f'If you only read five results, you miss it. Can a second model bring it into view?')
primary = payload["summary"]["depths"]["100"]
lo,hi = primary["ci"]["ndcg@10"]
phrase = "includes zero" if lo <= 0 <= hi else "excludes zero"
note = (f'The observed change was {primary["delta"]:+.5f}. The paired 95% interval '
        f'[{lo:+.5f}, {hi:+.5f}] {phrase}. Treat the other budgets as exploratory. '
        'The baseline shares the same candidate set, so this difference measures ordering within that set.')
src = (root/"lesson.md").read_text(encoding="utf8").replace("CLAIM_EXAMPLE",intro).replace("INTERPRET",note)
src = src.replace("PAYLOAD","\n".join("    "+repr(s) for s in textwrap.wrap(packed,100)))
doc = nb.v4.new_notebook(metadata={"kernelspec":dict(name="python3",display_name="Python 3",language="python")})
for i,s in enumerate(src.split("\n@@\n")):
    cell = (nb.v4.new_code_cell if i%2 else nb.v4.new_markdown_cell)(s.strip())
    if "base64.b64decode" in s:
        cell.metadata["jupyter"] = {"source_hidden":True}
    doc.cells.append(cell)
NotebookClient(doc,kernel_name="python3",timeout=180,record_timing=False).execute()
nb.validate(doc)
nb.write(doc,root/"reranking.ipynb")
