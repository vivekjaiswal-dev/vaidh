"""Downloads the ONNX models from this project's GitHub Release the first time the app runs."""
import hashlib
import urllib.request

from .paths import ROOT

BASE = "https://github.com/vivekkash2125-star/vaidh/releases/download/models-v1/"
MODELS = [
    ("artifacts/dense/encoder.onnx", "dense_encoder.onnx", "18598c232460d7dafc93ef9905908ca3db80577aa38575f21bb1c5b6a195d506"),
    ("artifacts/reranker/with_hard_negatives/model.onnx", "reranker_with_hard_negatives.onnx", "9089744119e5fa814f5b731d2be070324990170ca93faaa84c0c2fe7f90ae0cc"),
    ("artifacts/reranker/without_hard_negatives/model.onnx", "reranker_without_hard_negatives.onnx", "209d0adb67e865fe2354f64f5c4ba863fba81adb4d8a4fa35970e556e716f854"),
    ("artifacts/meeting/initial/model.onnx", "meeting_initial.onnx", "a4b4926ccaba470ae514f9e9ddce15eb5fbfc21e64e30b1288987ddad597ba4b"),
    ("artifacts/meeting/finetuned/model.onnx", "meeting_finetuned.onnx", "3dc6c490b3209de6560883166c9feb9a9e5c6af273321c85dac27e1adf991841"),
]


def ensure_models(log=print):
    for rel, name, digest in MODELS:
        target = ROOT / rel
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        log(f"downloading {name}")
        urllib.request.urlretrieve(BASE + name, tmp)
        h = hashlib.sha256()
        with open(tmp, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != digest:
            tmp.unlink()
            raise RuntimeError(f"checksum mismatch for {name}")
        tmp.replace(target)
