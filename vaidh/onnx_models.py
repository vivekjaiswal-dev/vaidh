"""Local inference for the models trained/exported in Colab. Uses onnxruntime + tokenizers only (no PyTorch needed).

Artifacts (created by train/*.py, copied into artifacts/):
  artifacts/dense/{encoder.onnx,tokenizer.json,chunk_embeddings.npy,chunk_ids.json,meta.json}
  artifacts/reranker/<config>/{model.onnx,tokenizer.json,meta.json}
  artifacts/meeting/{finetuned,initial}/{model.onnx,tokenizer.json,labels.json}
Every loader raises ModelUnavailable with a precise message instead of returning made-up output.
"""
import json
import time
from pathlib import Path

import numpy as np

from .paths import ART


class ModelUnavailable(RuntimeError):
    def __init__(self, step, path, hint):
        super().__init__(f"[{step}] model files not found at {path}. {hint}")
        self.step, self.path, self.hint = step, str(path), hint


class OnnxTextModel:
    def __init__(self, model_path, tokenizer_path, max_len=256, step="model"):
        model_path, tokenizer_path = Path(model_path), Path(tokenizer_path)
        for p in (model_path, tokenizer_path):
            if not p.exists():
                raise ModelUnavailable(step, p, "Train/export it in Colab (see colab/README.md) and copy it into artifacts/.")
        import onnxruntime as ort
        from tokenizers import Tokenizer
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.sess.get_inputs()}
        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.max_len = max_len
        meta_p = tokenizer_path.parent / "meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        self.tok.enable_padding(pad_id=meta.get("pad_id", 0), pad_token=meta.get("pad_token", "[PAD]"))
        self.path = model_path

    def run(self, a, b=None, batch=32):
        # same truncation rule as training: for pairs, only the second (context / passage) segment is shortened
        self.tok.enable_truncation(max_length=self.max_len, strategy="only_second" if b is not None else "longest_first")
        outs = []
        for i in range(0, len(a), batch):
            if b is None:
                enc = self.tok.encode_batch(a[i:i + batch])
            else:
                enc = self.tok.encode_batch(list(zip(a[i:i + batch], b[i:i + batch])))
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            outs.append(self.sess.run(None, feed)[0])
        return np.concatenate(outs, 0)


class DenseIndex:
    """Chunk embeddings were computed in Colab for ALL passages; queries are embedded locally with the same ONNX encoder."""
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, chunk_ids):
        d = ART / "dense"
        self.enc = OnnxTextModel(d / "encoder.onnx", d / "tokenizer.json", 64, "dense")
        emb_p, ids_p = d / "chunk_embeddings.npy", d / "chunk_ids.json"
        for p in (emb_p, ids_p):
            if not p.exists():
                raise ModelUnavailable("dense", p, "Run train/build_dense.py in Colab.")
        self.emb = np.load(emb_p).astype(np.float32)
        saved = json.loads(ids_p.read_text())
        if saved != chunk_ids:
            raise ModelUnavailable("dense", ids_p, "Chunk ids differ from the local chunking; rebuild chunks.jsonl and embeddings together.")
        self.meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        self._qcache = {}

    def scores(self, q):
        if q not in self._qcache:
            v = self.enc.run([self.QUERY_PREFIX + q])[0]
            self._qcache[q] = v / (np.linalg.norm(v) + 1e-9)
        return self.emb @ self._qcache[q]

    def coverage(self):
        return {"passages": int(self.emb.shape[0]), "dim": int(self.emb.shape[1]), **{k: self.meta.get(k) for k in ("records", "words", "model")}}


class OnnxReranker:
    def __init__(self, config):
        d = ART / "reranker" / config
        self.config = config
        self.m = OnnxTextModel(d / "model.onnx", d / "tokenizer.json", 384, f"reranker:{config}")
        self.meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}

    def score(self, question, passages):
        t = time.time()
        logits = self.m.run([question] * len(passages), list(passages))
        s = logits.reshape(len(passages), -1)[:, -1]
        self.last_ms = (time.time() - t) * 1000
        return s.astype(float)


def available_rerankers():
    d = ART / "reranker"
    return sorted(p.name for p in d.iterdir() if (p / "model.onnx").exists()) if d.exists() else []


class OnnxRoleClassifier:
    def __init__(self, which="finetuned"):
        d = ART / "meeting" / which
        self.which = which
        self.m = OnnxTextModel(d / "model.onnx", d / "tokenizer.json", 320, f"meeting:{which}")
        lab = d / "labels.json"
        if not lab.exists():
            raise ModelUnavailable(f"meeting:{which}", lab, "labels.json missing.")
        self.labels = json.loads(lab.read_text())  # {"0": "OTHER", ...}
        self.id2name = {int(k): v for k, v in self.labels.items()}

    def predict(self, texts_a, texts_b):
        logits = self.m.run(texts_a, texts_b, batch=16)
        e = np.exp(logits - logits.max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
        return [{"label": self.id2name[int(i)], "prob": float(p[k, i]), "probs": {self.id2name[j]: float(p[k, j]) for j in range(p.shape[1])}}
                for k, i in enumerate(p.argmax(1))]
