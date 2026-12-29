"""Task 4 part 2: initial vs fine-tuned role classifier on public_eval (same architecture, spans, context rules).
Needs artifacts/meeting/{initial,finetuned}/ from Colab. Writes outputs/meeting_eval.json and outputs/minutes_client_a_predicted.json."""
import json, sys, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from vaidh.meeting_data import build_inputs, classification_report, label_schema, load_split
from vaidh.minutes import build_minutes, minutes_markdown
from vaidh.onnx_models import ModelUnavailable, OnnxRoleClassifier
from vaidh.paths import OUT

names = label_schema()
rows = load_split("public_eval")
res = {}
for which in ("initial", "finetuned"):
    try:
        clf = OnnxRoleClassifier(which)
    except ModelUnavailable as e:
        print(which, "unavailable:", e); continue
    gold, pred, preds_by_meeting = [], [], {}
    for m in rows:
        a_b = build_inputs(m["spans"])
        out = clf.predict([a for a, _ in a_b], [b for _, b in a_b])
        preds_by_meeting[m["source_file"]] = out
        gold += [s["label"] for s in m["spans"]]; pred += [o["label"] for o in out]
    res[which] = classification_report(gold, pred, names)
    print(f"{which:9} macro-F1 {res[which]['macro_f1']:.3f} accuracy {res[which]['accuracy']:.3f} over {res[which]['n']} spans")
    if which == "finetuned":
        m = next(x for x in rows if "client_a" in x["source_file"])
        spans = [{**s, "role": o["label"]} for s, o in zip(m["spans"], preds_by_meeting[m["source_file"]])]
        mins = build_minutes(spans, m["meeting_date"])
        (OUT / "minutes_client_a_predicted.json").write_text(json.dumps(mins, indent=1, ensure_ascii=False), encoding="utf-8")
        print(minutes_markdown(mins))
(OUT / "meeting_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
