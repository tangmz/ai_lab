"""Execute each lesson in a fresh kernel without rewriting tracked output."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
paths = sorted(root.glob("*/*/*.ipynb"))
if not paths:
    raise SystemExit("No lesson notebooks found")

for path in paths:
    doc = nbformat.read(path, as_version=4)
    nbformat.validate(doc)
    NotebookClient(doc, timeout=120, kernel_name="python3").execute(cwd=str(path.parent))
    nbformat.validate(doc)
    print(f"Passed {path.relative_to(root)}")
