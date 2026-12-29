"""Builds submission/vaidh_code.zip (code, README, report, checked pairs, logs, small artifacts) and submission/vaidh_models.zip (ONNX models).
Excludes .venv, caches, keys, __pycache__, dist, submission, the Colab bundle and the assignment's own data."""
import zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "submission"; OUT.mkdir(exist_ok=True)
SKIP_DIRS = {".venv", "__pycache__", "dist", "submission", ".git", "cache", ".streamlit"}
SKIP_SUFFIX = {".pyc", ".env", ".pem", ".key"}
files = [p for p in sorted(ROOT.rglob("*")) if p.is_file() and not any(x in SKIP_DIRS for x in p.relative_to(ROOT).parts) and p.suffix not in SKIP_SUFFIX]
is_model = lambda p: p.suffix == ".onnx" or p.name == "chunk_embeddings.npy"
for name, sel in (("vaidh_code.zip", [p for p in files if not is_model(p)]), ("vaidh_models.zip", [p for p in files if is_model(p)])):
    with zipfile.ZipFile(OUT / name, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sel:
            z.write(p, ("vaidh/" if name.endswith("code.zip") else "") + p.relative_to(ROOT).as_posix())
    print(name, len(sel), "files", round((OUT / name).stat().st_size / 1e6, 1), "MB")
