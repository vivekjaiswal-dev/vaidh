"""Task 1: native PDF text, corruption check, OCR hand-off, rule-based NER with source offsets, CER/entity metrics."""
import io
import json
import re
import unicodedata

import pymupdf

from .paths import ART, PACK

# ---------------------------------------------------------------- native extraction
def native_page_text(pdf_path, page_no):
    """page_no is the 1-based physical viewer page. Offsets elsewhere refer to this exact string."""
    with pymupdf.open(str(pdf_path)) as d:
        if not 1 <= page_no <= d.page_count:
            raise ValueError(f"page {page_no} out of range 1..{d.page_count}")
        pg = d[page_no - 1]
        return pg.get_text(), {"page_count": d.page_count, "images_on_page": len(pg.get_images())}


_DEV = re.compile(r"[\u0900-\u097F]")
_DEV_MATRA_START = re.compile(r"(?:^|\s)[\u093E-\u094C\u0962\u0963]")  # a word cannot start with a vowel sign


def text_quality(text):
    """Heuristic corruption check. Returns dict(ok, reason, metrics)."""
    n = len(text.strip())
    if n < 20:
        return {"ok": False, "reason": "no_selectable_text (image-only page -> OCR)", "metrics": {"chars": n}}
    dev = len(_DEV.findall(text))
    if dev > 50:
        words = len(text.split())
        bad = len(_DEV_MATRA_START.findall(text))
        ratio = bad / max(1, words)
        # legacy-font PDFs map conjuncts/vowel signs wrongly: many words start with a dependent vowel sign
        if ratio > 0.03:
            return {"ok": False, "reason": f"devanagari_mapping_corrupted ({bad} words start with a vowel sign)",
                    "metrics": {"chars": n, "bad_word_start_ratio": round(ratio, 3)}}
    repl = text.count("\ufffd")
    if repl / max(1, n) > 0.01:
        return {"ok": False, "reason": "replacement_characters", "metrics": {"chars": n}}
    return {"ok": True, "reason": "native text looks sound", "metrics": {"chars": n}}


def load_ocr_cache(doc_key):
    p = ART / "ocr" / f"{doc_key}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def extract_page(pdf_path, page_no, doc_key=None, language="en"):
    """Native first; on failed quality check switch to cached OCR (produced in Colab) with a clear status."""
    text, info = native_page_text(pdf_path, page_no)
    q = text_quality(text)
    res = {"method": "native", "text": text, "quality": q, "info": info, "page": page_no, "language": language,
           "offset_representation": "native_pdf_page_text"}
    if not q["ok"]:
        ocr = load_ocr_cache(doc_key) if doc_key else None
        if ocr:
            res.update({"method": "ocr", "text": ocr["text"], "ocr": {k: v for k, v in ocr.items() if k != "text"},
                        "switched_because": q["reason"], "offset_representation": "ocr_text"})
        else:
            res.update({"method": "failed", "text": text if q["ok"] else "", "native_text_rejected": text,
                        "error": f"native extraction rejected ({q['reason']}) and no OCR output cached "
                                 f"for '{doc_key}'. Run step 4 of colab/vaidh_colab.ipynb (train/ocr_scans.py) and copy artifacts/ocr/ here."})
    return res


def render_page_png(pdf_path, page_no, highlight=None, zoom=1.6):
    """PNG bytes of the page; optional highlight of an exact sentence (native text only)."""
    with pymupdf.open(str(pdf_path)) as d:
        pg = d[page_no - 1]
        if highlight:
            for line in [s for s in re.split(r"\s*\n\s*", highlight) if s.strip()]:
                for rect in pg.search_for(line.strip()):
                    pg.add_highlight_annot(rect)
            # search per-line may miss wrapped fragments; also try the whole sentence normalised
            whole = " ".join(highlight.split())
            for rect in pg.search_for(whole):
                pg.add_highlight_annot(rect)
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
        return pix.tobytes("png")


# ---------------------------------------------------------------- sentences
_LABEL = re.compile(r"^(?:[A-Z]\d+\.\s*)")


def sentences(text):
    """Sentence spans (start, end, text) in the exact page string; leading paragraph labels (P1., R2.) are skipped."""
    out = []
    start = 0
    i, n = 0, len(text)
    bounds = []
    while i < n:
        if text[i] == "." and (i + 1 >= n or text[i + 1].isspace()):
            # a period ends a sentence unless it is inside an amount/abbreviation like 'No.' 'Rs.' 's.' 'v.'
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            prev = re.search(r"(\b\w{1,3})$", text[max(0, i - 4):i])
            nxt_upper = j >= n or text[j].isupper() or text[j] in "(\u201c\"'"
            if nxt_upper and not (prev and prev.group(1).lower() in {"no", "rs", "s", "v", "vs", "mr", "dr", "ors"}):
                bounds.append((start, i + 1)); start = j; i = j; continue
        i += 1
    if start < n:
        bounds.append((start, n))
    for s, e in bounds:
        seg = text[s:e]
        lead = len(seg) - len(seg.lstrip())
        m = _LABEL.match(seg[lead:])
        if m:
            lead += m.end()
        s2 = s + lead
        if s2 < e and text[s2:e].strip():
            out.append((s2, e, text[s2:e]))
    return out


# ---------------------------------------------------------------- NER (rules)
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
PATTERNS = [
    ("AMOUNT", re.compile(r"(?:INR|Rs\.?|₹)\s?\d+(?:,\d{2,3})*(?:\.\d+)?(?:/-)?|\d+(?:,\d{2,3})*(?:\.\d+)?\s?(?:रुपये|रुपए)", re.I)),
    ("DATE", re.compile(rf"\b\d{{1,2}}\s(?:{MONTHS})\s\d{{4}}\b|\b(?:{MONTHS})\s\d{{1,2}},?\s\d{{4}}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b")),
    ("LAW_REF", re.compile(r"\b(?:Section|Sections|Sec\.|S\.|s\.)\s?\d+[A-Za-z]?(?:\(\d+\))?(?:\s(?:of|to)\s(?:the\s)?(?:Indian\s)?[A-Z][A-Za-z&]+(?:\s[A-Z][A-Za-z&]+)*(?:\sAct)?(?:,?\s\d{4})?)?"
                           r"|\b(?:The\s)?(?:Indian\s)?(?:Contract|Arbitration and Conciliation|Limitation)\sAct(?:,\s\d{4})?")),
    ("REFERENCE_ID", re.compile(r"\b(?:[A-Z]{1,5}-)+(?:[A-Z]+-)?\d[\w-]*\b|\b[A-Z]{2,6}-[A-Z]{2,}-\d+\b")),
]
ORG_SUFFIX = r"(?:Components|Assemblies|Trading|Devices|Industries|Ltd|Limited|Corporation|Company|Enterprises|Traders|Pvt)"
ORG = re.compile(rf"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\s{ORG_SUFFIX}\b")


def extract_entities(text, source=None):
    """Entities with exact char offsets into `text`. Overlaps resolved by label priority and length."""
    found = []
    for label, rx in PATTERNS:
        for m in rx.finditer(text):
            found.append({"label": label, "text": m.group(0).strip(), "start": m.start(), "end": m.start() + len(m.group(0).rstrip())})
    for m in ORG.finditer(text):
        found.append({"label": "ORG", "text": m.group(0), "start": m.start(), "end": m.end()})
    prio = {"AMOUNT": 0, "DATE": 1, "REFERENCE_ID": 2, "LAW_REF": 3, "ORG": 4}
    found.sort(key=lambda e: (prio[e["label"]], -(e["end"] - e["start"])))
    kept = []
    for e in found:
        if not any(e["start"] < k["end"] and k["start"] < e["end"] for k in kept):
            kept.append(e)
    kept.sort(key=lambda e: e["start"])
    for e in kept:
        e["source"] = source
    return kept


# ---------------------------------------------------------------- metrics
def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalise_for_cer(s, mode="ws"):
    """mode 'exact' keeps everything; 'ws' applies NFC and collapses all whitespace runs to one space (same rule on both sides)."""
    if mode == "exact":
        return s
    return " ".join(unicodedata.normalize("NFC", s).split())


def cer(pred, ref, mode="ws"):
    p, r = normalise_for_cer(pred, mode), normalise_for_cer(ref, mode)
    return levenshtein(p, r) / max(1, len(r)), len(r)


def entity_prf(pred, gold):
    """pred/gold: iterables of (text, label); set-level exact-span + label match."""
    P, G = set(pred), set(gold)
    tp = len(P & G)
    prec = tp / len(P) if P else 0.0
    rec = tp / len(G) if G else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "n_pred": len(P), "n_gold": len(G),
            "missed": sorted(G - P), "wrong": sorted(P - G)}
