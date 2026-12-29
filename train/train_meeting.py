"""Colab: Task 4 contextual semantic-role classifier for legal meetings (12 roles).

Model        : distilroberta-base (82M params), full fine-tuning, 12-way sequence-classification head.
Input        : text pair  (A) "speaker: target span"   (B) "before: prev<=3 spans || after: next<=2 spans"   [vaidh/meeting_data.py]
Initial model: SAME architecture, tokenizer, label mapping, spans and context rule, but the pretrained weights are untouched and the
               12-way head is randomly initialised (seed 0). It predicts essentially arbitrary roles; it is the 'before' reference.
Fine-tuned   : trained on train.jsonl (80 meetings); epoch chosen by dev macro-F1 (dev = 10 meetings, only used for selection).
Evaluation   : both models, same 10 public_eval meetings, evaluated ONCE after selection. Gold labels / origin / split ids are never features.
Run:  python train/train_meeting.py [--smoke]
"""
import argparse
import json
import random
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, JsonlLog, device, export_onnx  # noqa: E402
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from vaidh.meeting_data import build_inputs, check_offsets, classification_report, label_schema, load_split
from vaidh.paths import ART, OUT

BASE, LR, BS, MAX_EPOCH, MAXLEN, SEED = "distilroberta-base", 3e-5, 16, 8, 320, 0


def examples(split, limit=None):
    ex = []
    for m in load_split(split)[:limit]:
        assert check_offsets(m), m["meeting_id"]
        for sp, (a, b) in zip(m["spans"], build_inputs(m["spans"])):
            ex.append({"meeting_id": m["meeting_id"], "span_id": sp["span_id"], "a": a, "b": b, "gold": sp["label"]})
    return ex


def predict(model, tok, ex, dev):
    model.eval(); probs = []
    with torch.no_grad():
        for i in range(0, len(ex), 32):
            b = ex[i:i + 32]
            enc = tok([e["a"] for e in b], [e["b"] for e in b], padding=True, truncation="only_second", max_length=MAXLEN, return_tensors="pt").to(dev)
            probs.append(torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
    return np.concatenate(probs)


def make_model(names, dev):
    torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
    return AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(names), id2label=names, label2id={v: k for k, v in names.items()}).to(dev)


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


def report_and_save(tag, model, tok, ex, names, dev, log):
    pr = predict(model, tok, ex, dev)
    pred = [names[int(i)] for i in pr.argmax(1)]
    rep = classification_report([e["gold"] for e in ex], pred, names)
    with open(OUT / f"meeting_predictions_{tag}.jsonl", "w", encoding="utf-8") as f:
        for e, p, row in zip(ex, pred, pr):
            f.write(json.dumps({"meeting_id": e["meeting_id"], "span_id": e["span_id"], "gold": e["gold"], "pred": p, "prob": float(row.max())}) + "\n")
    (OUT / f"meeting_metrics_{tag}.json").write_text(json.dumps(rep, indent=1))
    log(event="report", tag=tag, macro_f1=rep["macro_f1"], accuracy=rep["accuracy"], n=rep["n"])
    return rep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    lim = 3 if a.smoke else None
    dev = device(); names = label_schema(); log = JsonlLog(OUT / "meeting_training_log.jsonl")
    tok = AutoTokenizer.from_pretrained(BASE)
    tr, dv, ev = examples("train", lim), examples("dev", lim), examples("public_eval", lim)
    log(event="start", base=BASE, device=str(dev), n_train=len(tr), n_dev=len(dv), n_public_eval=len(ev), lr=LR, batch=BS,
        max_epoch=1 if a.smoke else MAX_EPOCH, context={"prev": 3, "next": 2}, labels=names)

    # ---------------- initial (untrained head) model: dev only for logging; public_eval after selection
    initial = make_model(names, dev)
    init_dev = classification_report([e["gold"] for e in dv], [names[int(i)] for i in predict(initial, tok, dv, dev).argmax(1)], names)
    log(event="initial_dev", macro_f1=init_dev["macro_f1"], accuracy=init_dev["accuracy"])

    # ---------------- fine-tune
    model = make_model(names, dev)
    id_of = {v: k for k, v in names.items()}
    n_ep = 1 if a.smoke else MAX_EPOCH
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = n_ep * ((len(tr) + BS - 1) // BS)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    rng = random.Random(SEED)
    best = (-1.0, 0, None)
    for ep in range(1, n_ep + 1):
        model.train(); order = list(range(len(tr))); rng.shuffle(order); tot = 0.0; t0 = time.time()
        for i in range(0, len(order), BS):
            b = [tr[j] for j in order[i:i + BS]]
            enc = tok([e["a"] for e in b], [e["b"] for e in b], padding=True, truncation="only_second", max_length=MAXLEN, return_tensors="pt").to(dev)
            y = torch.tensor([id_of[e["gold"]] for e in b], device=dev)
            loss = torch.nn.functional.cross_entropy(model(**enc).logits, y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item() * len(b)
        rep = classification_report([e["gold"] for e in dv], [names[int(i)] for i in predict(model, tok, dv, dev).argmax(1)], names)
        log(event="epoch", epoch=ep, train_loss=tot / len(tr), dev_macro_f1=rep["macro_f1"], dev_accuracy=rep["accuracy"], seconds=round(time.time() - t0, 1))
        if rep["macro_f1"] > best[0]:
            best = (rep["macro_f1"], ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    log(event="selected", epoch=best[1], dev_macro_f1=best[0], rule="best dev macro-F1; public_eval not used")

    # ---------------- single public_eval pass for both models + dev reports
    for tag, m, ex in (("initial_dev", initial, dv), ("finetuned_dev", model, dv), ("initial_public_eval", initial, ev), ("finetuned_public_eval", model, ev)):
        report_and_save(tag, m, tok, ex, names, dev, log)

    # ---------------- export both to ONNX for the app
    probe = ev[:3]; model.eval(); initial.eval()
    for which, m in (("finetuned", model), ("initial", initial)):
        out = ART / "meeting" / which
        with torch.no_grad():
            enc = tok([e["a"] for e in probe], [e["b"] for e in probe], padding=True, truncation="only_second", max_length=MAXLEN, return_tensors="pt").to(dev)
            ref = m(**enc).logits.float().cpu().numpy()
        export_onnx(Wrap(m), tok, out, ("input_ids", "attention_mask"), "logits", example_pair=True,
                    extra_meta={"which": which, "base": BASE, "selected_epoch": best[1] if which == "finetuned" else 0})
        (out / "labels.json").write_text(json.dumps({str(k): v for k, v in names.items()}))
        from vaidh.onnx_models import OnnxTextModel
        got = OnnxTextModel(out / "model.onnx", out / "tokenizer.json", MAXLEN).run([e["a"] for e in probe], [e["b"] for e in probe])
        d = float(np.abs(got - ref).max()); assert d < 1e-3, d
        log(event="exported", which=which, onnx_vs_torch_max_abs_diff=d)
    print("DONE. Copy artifacts/meeting/ and outputs/meeting_* back to the laptop.")


if __name__ == "__main__":
    main()
