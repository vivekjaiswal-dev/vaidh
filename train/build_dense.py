"""Colab: embed ALL passages (244 records / 1M words) with bge-small-en-v1.5 and export the query encoder to ONNX.

Run:  python train/build_dense.py            (about 2-4 minutes on a Colab T4)
Out:  artifacts/dense/{encoder.onnx, tokenizer.json, chunk_embeddings.npy, chunk_ids.json, meta.json}
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, device, export_onnx, check_onnx  # noqa: E402
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from vaidh.corpus import coverage, load_chunks
from vaidh.paths import ART

MODEL = "BAAI/bge-small-en-v1.5"


class Encoder(torch.nn.Module):
    """CLS pooling + L2 normalisation baked into the graph so local code only needs onnxruntime."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        h = self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(h, dim=-1)


def main():
    out = ART / "dense"
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = Encoder(AutoModel.from_pretrained(MODEL)).eval().to(device())
    chunks = load_chunks()
    texts = [c["text"] for c in chunks]
    order = np.argsort([len(t) for t in texts])
    embs = np.zeros((len(texts), 384), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(order), 64):
            idx = order[i:i + 64]
            b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=320, return_tensors="pt").to(device())
            embs[idx] = enc(b["input_ids"], b["attention_mask"]).cpu().numpy()
    print("encoded", len(texts), "passages in", round(time.time() - t0, 1), "s")
    np.save(out / "chunk_embeddings.npy", embs)
    (out / "chunk_ids.json").write_text(json.dumps([c["chunk_id"] for c in chunks]))
    cov = coverage()
    meta = export_onnx(enc, tok, out, ("input_ids", "attention_mask"), "embedding",
                       extra_meta={"model": MODEL, "records": cov["records"], "words": cov["words"], "passages": len(texts)})
    (out / "encoder.onnx").unlink(missing_ok=True)
    (out / "model.onnx").rename(out / "encoder.onnx")
    # parity check on a few queries
    enc = enc.to(device())      # export_onnx moved the model to CPU
    qs = [DenseQ + q for q in ("what limit does section 74 place on compensation", "arbitration agreement expert decision")]
    with torch.no_grad():
        b = tok(qs, padding=True, return_tensors="pt").to(device())
        ref = enc(b["input_ids"], b["attention_mask"]).cpu().numpy()
    from vaidh.onnx_models import OnnxTextModel
    got = OnnxTextModel(out / "encoder.onnx", out / "tokenizer.json", 64).run(qs)
    print("ONNX vs PyTorch max abs diff:", float(np.abs(got - ref).max()))
    assert np.abs(got - ref).max() < 1e-3
    print("done", meta)


DenseQ = "Represent this sentence for searching relevant passages: "

if __name__ == "__main__":
    main()
