"""Colab helper: dynamic int8 quantisation of the two meeting ONNX models (317 MB -> ~80 MB each) so the project stays small enough to ship.
The local app and scripts/eval_meeting.py then measure the quantised models, so the reported initial-vs-fine-tuned numbers are for what is shipped."""
import shutil, zipfile
from pathlib import Path
from onnxruntime.quantization import QuantType, quantize_dynamic

SRC, DST = Path("/content/vaidh/artifacts/meeting"), Path("/content/q/artifacts/meeting")
for which in ("finetuned", "initial"):
    out = DST / which
    out.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(SRC / which / "model.onnx"), str(out / "model.onnx"), weight_type=QuantType.QInt8)
    for f in ("tokenizer.json", "labels.json", "meta.json"):
        shutil.copy(SRC / which / f, out / f)
    print(which, round((out / "model.onnx").stat().st_size / 1e6, 1), "MB")
with zipfile.ZipFile("/content/q.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in DST.rglob("*"):
        if p.is_file():
            z.write(p, p.relative_to("/content/q").as_posix())
print("q.zip", round(Path("/content/q.zip").stat().st_size / 1e6, 1), "MB")
