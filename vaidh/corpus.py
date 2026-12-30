"""Legal library loading and passage chunking (text is never re-cleaned; offsets are code points)."""
import json
import re
from functools import lru_cache

from .paths import DATA, ART

CHUNK_WORDS = 160      # target words per passage
OVERLAP_WORDS = 40     # words shared with the previous passage
_WORD = re.compile(r"\S+")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=1)
def load_documents():
    docs = read_jsonl(DATA / "clean_corpus" / "documents.jsonl")
    return {d["document_id"]: d for d in docs}


@lru_cache(maxsize=1)
def load_splits():
    return {r["document_id"]: r for r in read_jsonl(DATA / "clean_corpus" / "splits.jsonl")}


def coverage():
    docs = load_documents()
    words = sum(len(d["text"].split()) for d in docs.values())
    return {"records": len(docs), "words": words}


def chunk_document(doc, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Word-window chunks that end at a sentence boundary when one is near.

    Returns dicts with chunk_id, document_id, start, end (char offsets into doc['text']) and text.
    """
    text = doc["text"]
    spans = [(m.start(), m.end()) for m in _WORD.finditer(text)]
    n = len(spans)
    out = []
    i = 0
    step_min = max(1, size - overlap)
    while i < n:
        j = min(n, i + size)
        # snap the end to a sentence/paragraph boundary within +-25 words
        best = None
        for k in range(max(i + 40, j - 25), min(n, j + 25) + 1):
            if k <= i:
                continue
            tok = text[spans[k - 1][0]:spans[k - 1][1]]
            if tok.endswith((".", "?", "!", ".\"", ".”")):
                best = k
                if k >= j:
                    break
        if best is not None and n - j > 40:
            j = best
        start, end = spans[i][0], spans[j - 1][1]
        out.append({
            "chunk_id": f"{doc['document_id']}#{len(out):04d}",
            "document_id": doc["document_id"],
            "start": start,
            "end": end,
            "text": text[start:end],
        })
        if j >= n:
            break
        i = max(i + step_min, j - overlap)
    return out


@lru_cache(maxsize=1)
def load_chunks():
    """All passages for all 244 records (cached on disk as JSONL)."""
    cache = ART / "chunks.jsonl"
    if cache.exists():
        return read_jsonl(cache)
    chunks = []
    for doc in load_documents().values():
        chunks.extend(chunk_document(doc))
    with open(cache, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return chunks


def doc_meta(document_id):
    d = load_documents()[document_id]
    s = load_splits().get(document_id, {})
    return {
        "document_id": document_id, "title": d.get("title"), "court": d.get("court"),
        "decision_date": d.get("decision_date"), "document_type": d.get("document_type"),
        "case_family_id": d.get("case_family_id"), "split": s.get("split"),
    }
