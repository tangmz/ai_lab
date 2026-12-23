"""Execute lesson.md in a new kernel. Set INDEX07 for the live demonstration."""

from pathlib import Path
import re
import nbformat as nb
from nbclient import NotebookClient

root = Path(__file__).resolve().parent
parts = re.split(r"~~~python\n|~~~\n", (root / "lesson.md").read_text(encoding="utf8"))
doc = nb.v4.new_notebook()
for i, part in enumerate(parts):
    cell = nb.v4.new_code_cell if i % 2 else nb.v4.new_markdown_cell
    doc.cells.append(cell(part.strip()))
NotebookClient(doc, timeout=600, kernel_name="python3").execute(cwd=str(root))
# Leave local paths and weight-loading progress out of the published notebook.
for cell in doc.cells:
    if cell.cell_type == "code":
        cell.outputs = [out for out in cell.outputs if out.get("name") != "stderr"]
nb.validate(doc)
nb.write(doc, root / "engine.ipynb")
