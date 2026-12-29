"""Colab: OCR for the image-only / unreadable pages (Task 1) with EasyOCR, saved so the laptop app can load them.

Pages OCR'd (required_inputs.json, physical page numbers from 1):
  controlled_ocr_en_scan.pdf p1  (image only)         -> artifacts/ocr/controlled-ocr-en__v1.json
  controlled_ocr_hi_scan.pdf p1  (image only)         -> artifacts/ocr/controlled-ocr-hi__v1.json
  statute_contract_source_hi.pdf p2 (native text is mis-mapped; vaidh.extract.text_quality rejects it)
                                                      -> artifacts/ocr/statute-contract-source-hi__download-snapshot.json
Run: python train/ocr_scans.py
"""
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402
import numpy as np
import pymupdf

from vaidh.paths import ART, PACK

JOBS = [
    ("controlled-ocr-en__v1", "data/raw_pdfs/controlled_ocr_en_scan.pdf", 1, ["en"]),
    ("controlled-ocr-hi__v1", "data/raw_pdfs/controlled_ocr_hi_scan.pdf", 1, ["hi", "en"]),
    ("statute-contract-source-hi__download-snapshot", "data/raw_pdfs/statute_contract_source_hi.pdf", 2, ["hi", "en"]),
]


def render(pdf, page, zoom=3.0):
    with pymupdf.open(str(pdf)) as d:
        pix = d[page - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
        return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()


def group_lines(items):
    """items: (bbox, text, conf). Group boxes whose vertical centres are close into reading-order lines."""
    boxes = []
    for bbox, text, conf in items:
        ys = [p[1] for p in bbox]; xs = [p[0] for p in bbox]
        boxes.append({"x": min(xs), "y": (min(ys) + max(ys)) / 2, "h": max(ys) - min(ys), "text": text, "conf": float(conf)})
    boxes.sort(key=lambda b: b["y"])
    med_h = statistics.median([b["h"] for b in boxes]) if boxes else 10
    lines, cur = [], []
    for b in boxes:
        if cur and abs(b["y"] - statistics.mean(x["y"] for x in cur)) > 0.6 * med_h:
            lines.append(cur); cur = []
        cur.append(b)
    if cur:
        lines.append(cur)
    return [{"text": " ".join(x["text"] for x in sorted(l, key=lambda b: b["x"])), "conf": statistics.mean(x["conf"] for x in l)} for l in lines]


def main():
    import easyocr
    (ART / "ocr").mkdir(parents=True, exist_ok=True)
    readers = {}
    for key, rel, page, langs in JOBS:
        t0 = time.time()
        lk = tuple(langs)
        readers.setdefault(lk, easyocr.Reader(list(langs), gpu=True))
        res = readers[lk].readtext(render(PACK / rel, page), detail=1, paragraph=False)
        lines = group_lines(res)
        out = {"document_key": key, "source_file": rel, "page": page, "engine": f"easyocr {easyocr.__version__}", "languages": langs,
               "text": "\n".join(l["text"] for l in lines), "lines": lines, "mean_confidence": float(np.mean([l["conf"] for l in lines])) if lines else 0.0,
               "seconds": round(time.time() - t0, 1), "zoom": 3.0}
        (ART / "ocr" / f"{key}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(key, "lines", len(lines), "conf %.2f" % out["mean_confidence"], "\n", out["text"][:400], "\n")


if __name__ == "__main__":
    main()
