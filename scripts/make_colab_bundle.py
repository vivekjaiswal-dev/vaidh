"""Zips everything Colab needs (code + training data + the supplied data folder) into dist/vaidh_colab_bundle.zip."""
import sys, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vaidh.paths import PACK

dist = ROOT / "dist"; dist.mkdir(exist_ok=True)
out = dist / "vaidh_colab_bundle.zip"
include = ["vaidh", "train", "scripts", "training_data", "colab", "requirements.txt"]
skip = {"__pycache__", ".venv", "cache"}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for name in include:
        p = ROOT / name
        files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
        for f in files:
            if skip & set(f.parts) or f.suffix == ".pyc":
                continue
            z.write(f, "vaidh/" + str(f.relative_to(ROOT)).replace("\\", "/"))
    # artifacts/chunks.jsonl must be identical locally and in Colab (embeddings are indexed by chunk id)
    z.write(ROOT / "artifacts" / "chunks.jsonl", "vaidh/artifacts/chunks.jsonl")
    for f in PACK.rglob("*"):
        if f.is_file():
            z.write(f, "student_pack/Applied_AI_Student_Pack/" + str(f.relative_to(PACK)).replace("\\", "/"))
print(out, round(out.stat().st_size / 1e6, 1), "MB")
