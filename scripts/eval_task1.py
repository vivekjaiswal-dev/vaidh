"""Task 1 evaluation: extraction method per required page, entity precision/recall/F1 vs the hand-checked list, OCR CER vs the supplied
references (needs artifacts/ocr/ from Colab), duplicate-upload recognition. Writes outputs/task1_eval.json."""
import json, sys, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from vaidh.corpus import read_jsonl
from vaidh.extract import extract_entities, extract_page, entity_prf, cer, text_quality, native_page_text
from vaidh.paths import DATA, OUT, PACK, TRAIN_DATA
from vaidh.workspace import Registry

req = json.loads((DATA / "required_inputs.json").read_text(encoding="utf-8"))
reg = Registry()
out = {"pages": [], "entity_eval": {}, "ocr_eval": {}, "duplicate": None}
norm = lambda s: " ".join(s.split())

keys = {"data/raw_pdfs/statute-contract_source_en.pdf": "statute-contract-extract-source__download-snapshot",
        "data/raw_pdfs/statute_contract_source_hi.pdf": "statute-contract-source-hi__download-snapshot",
        "data/raw_pdfs/controlled_ocr_en_scan.pdf": "controlled-ocr-en__v1",
        "data/raw_pdfs/controlled_ocr_hi_scan.pdf": "controlled-ocr-hi__v1"}
for s in req["pdf_processing_samples"]:
    key = keys[s["path"]]
    for pg in s["pages"]:
        r = extract_page(PACK / s["path"], pg, doc_key=key, language=s["language"])
        ents = extract_entities(r["text"]) if r["text"] else []
        out["pages"].append({"file": s["path"], "page": pg, "method": r["method"], "quality": r["quality"], "chars": len(r["text"]),
                             "n_entities": len(ents), "error": r.get("error"), "switched_because": r.get("switched_because")})
        print(f"{Path(s['path']).name:36} p{pg} method={r['method']:7} chars={len(r['text']):5} entities={len(ents):3} quality={r['quality']['reason'][:60]}")
        if r["method"] == "failed":
            print("    ->", r["error"][:140])

# ---- entities vs checked list
gold = json.loads((TRAIN_DATA / "ner_gold.json").read_text(encoding="utf-8"))["documents"]
ocr_en = None
tp = npred = ngold = 0
for rel, g in gold.items():
    path = PACK / "data" / ("matters" if rel.startswith("matter-") else "") / rel
    if "controlled_ocr_en" in rel:                      # image-only: entities come from OCR text
        from vaidh.extract import load_ocr_cache
        c = load_ocr_cache("controlled-ocr-en__v1")
        if not c:
            print("  (entity eval of the English scan skipped: OCR output not available yet)"); continue
        text = c["text"]
    else:
        text, _ = native_page_text(path, 1)
    pred = {(norm(e["text"]), e["label"]) for e in extract_entities(text)}
    res = entity_prf(pred, [(norm(a), b) for a, b in g])
    out["entity_eval"][rel] = {k: v for k, v in res.items()}
    tp += res["tp"]; npred += res["n_pred"]; ngold += res["n_gold"]
    print(f"NER {rel:36} P {res['precision']:.2f} R {res['recall']:.2f} F1 {res['f1']:.2f} | missed {res['missed']} wrong {res['wrong']}")
P = tp / npred if npred else 0; R = tp / ngold if ngold else 0
out["entity_micro"] = {"precision": P, "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0, "n_docs": len(out["entity_eval"]), "n_gold": ngold, "n_pred": npred, "tp": tp}
print("NER micro:", out["entity_micro"])

# ---- OCR CER (only if the Colab OCR output has been copied in)
from vaidh.extract import load_ocr_cache
for ref in read_jsonl(DATA / "references" / "ocr_ground_truth.jsonl"):
    key = {"controlled-ocr-en": "controlled-ocr-en__v1", "controlled-ocr-hi": "controlled-ocr-hi__v1"}[ref["document_id"]]
    c = load_ocr_cache(key)
    if not c:
        out["ocr_eval"][ref["document_id"]] = {"status": "OCR output not found - run Colab step 4"}; continue
    e, n = cer(c["text"], ref["reference_text"], "exact"); w, _ = cer(c["text"], ref["reference_text"], "ws")
    digits = c["text"].translate(str.maketrans("०१२३४५६७८९", "0123456789"))   # the Hindi page is OCR'd with Devanagari digits
    keep = {"480,000 / 4,80,000": any(x in digits for x in ("480,000", "4,80,000")), "80,000": "80,000" in digits,
            "negation": any(x in c["text"] for x in ("NOT", "नहीं"))}
    out["ocr_eval"][ref["document_id"]] = {"cer_exact": e, "cer_ws_normalised": w, "ref_chars": n, "preserved": keep, "engine": c.get("engine"), "mean_conf": c.get("mean_confidence")}
    print(f"OCR {ref['document_id']}: CER exact {e:.3f} / ws-normalised {w:.3f} over {n} chars | preserved {keep}")

# ---- duplicate-upload test
dup = reg.classify_upload("statute_contract_source_hi_duplicate.pdf", (PACK / "data/raw_pdfs/statute_contract_source_hi_duplicate.pdf").read_bytes(), "matter-a")
out["duplicate"] = dup; print("duplicate:", dup["kind"], "-", dup["message"])
corr = reg.classify_upload("response_v2.pdf", (PACK / "data/matters/matter-a/response_v2.pdf").read_bytes(), "matter-a")
print("v2 (known):", corr["kind"], "|", corr["message"][:100])
(OUT / "task1_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
