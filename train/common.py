"""Shared helpers for the Colab training scripts (need PyTorch + transformers; run in Colab, not on the Windows laptop)."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def export_onnx(model, tokenizer, out_dir, input_names, output_name, example_pair=False, extra_meta=None):
    """Export a HF sequence model wrapper to ONNX and save tokenizer.json + meta.json (pad id etc.)."""
    import torch
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.eval().cpu()
    texts = ["what is the rule", "second passage text"]
    enc = tokenizer(texts[:1], texts[1:], return_tensors="pt", padding=True) if example_pair else tokenizer(texts, return_tensors="pt", padding=True)
    args = tuple(enc[n] for n in input_names)
    dyn = {n: {0: "batch", 1: "seq"} for n in input_names}
    dyn[output_name] = {0: "batch"}
    kw = dict(input_names=list(input_names), output_names=[output_name], dynamic_axes=dyn, opset_version=17)
    try:
        torch.onnx.export(model, args, str(out_dir / "model.onnx"), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, args, str(out_dir / "model.onnx"), **kw)
    tokenizer.backend_tokenizer.save(str(out_dir / "tokenizer.json"))
    meta = {"pad_id": tokenizer.pad_token_id, "pad_token": tokenizer.pad_token, "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "onnx_sha256": sha256_file(out_dir / "model.onnx"), **(extra_meta or {})}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def check_onnx(onnx_path, tokenizer_json, meta, texts_a, texts_b, torch_out, atol=1e-3):
    """Compares exported model against the PyTorch outputs; raises if they differ."""
    import numpy as np
    from vaidh.onnx_models import OnnxTextModel
    m = OnnxTextModel(onnx_path, tokenizer_json, 320)
    got = m.run(texts_a, texts_b)
    diff = float(np.abs(got - torch_out).max())
    assert diff < atol, f"ONNX/PyTorch mismatch: max abs diff {diff}"
    return diff


class JsonlLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w", encoding="utf-8")

    def __call__(self, **kw):
        kw["t"] = time.strftime("%H:%M:%S")
        self.f.write(json.dumps(kw, ensure_ascii=False) + "\n")
        self.f.flush()
        print(json.dumps(kw, ensure_ascii=False))
