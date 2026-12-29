"""Meeting spans -> model inputs (shared by Colab training and local inference so context rules are identical) + metrics.

Model features: speaker + text of the target span, and speaker + text of up to PREV spans before / NEXT spans after it in the same
meeting. NOT used: gold labels, origin / original_turn_id, split ids, span ids, offsets.
"""
import json

from .corpus import read_jsonl
from .paths import DATA, PACK

PREV, NEXT = 3, 2


def label_schema():
    s = json.loads((DATA / "meetings" / "label_schema.json").read_text(encoding="utf-8"))
    return {int(x["id"]): x["name"] for x in s["labels"]}


def load_split(split):
    return read_jsonl(DATA / "meetings" / f"{split}.jsonl")


def _fmt(sp):
    return f"{sp['speaker']}: {sp['text']}"


def build_inputs(spans, prev=PREV, nxt=NEXT):
    """spans: ordered span dicts of ONE meeting. Returns list of (text_a, text_b)."""
    out = []
    for i, sp in enumerate(spans):
        before = " | ".join(_fmt(s) for s in spans[max(0, i - prev):i]) or "(start of meeting)"
        after = " | ".join(_fmt(s) for s in spans[i + 1:i + 1 + nxt]) or "(end of meeting)"
        out.append((_fmt(sp), f"before: {before} || after: {after}"))
    return out


def transcript(meeting_row):
    return (PACK / meeting_row["source_file"]).read_text(encoding="utf-8")


def check_offsets(meeting_row):
    t = transcript(meeting_row)
    return all(t[s["offset_start"]:s["offset_end"]] == s["text"] for s in meeting_row["spans"])


def classification_report(gold, pred, names):
    """names: {id: name}. gold/pred lists of names. Macro-F1 over ALL classes; undefined P/R/F1 -> 0."""
    rows, f1s = {}, []
    for n in names.values():
        tp = sum(1 for g, p in zip(gold, pred) if g == n and p == n)
        fp = sum(1 for g, p in zip(gold, pred) if g != n and p == n)
        fn = sum(1 for g, p in zip(gold, pred) if g == n and p != n)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows[n] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn, "predicted": tp + fp}
        f1s.append(f1)
    acc = sum(g == p for g, p in zip(gold, pred)) / max(1, len(gold))
    return {"macro_f1": sum(f1s) / len(f1s), "accuracy": acc, "n": len(gold), "per_class": rows}
