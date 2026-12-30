"""Print full chunk text by id: python scripts/show_chunks.py sc-xxxx#0014 ... (id prefixes allowed: first 4 hex chars of the doc id)."""
import sys, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from vaidh.corpus import load_chunks
ch = load_chunks()
for want in sys.argv[1:]:
    pre, num = want.split("#")
    for c in ch:
        if c["document_id"].startswith("sc-" + pre) and c["chunk_id"].endswith("#" + num):
            print(f"=== {c['chunk_id']} [{c['start']}:{c['end']}]\n{c['text']}\n")
