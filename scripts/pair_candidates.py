"""Helper for building the checked relevance pairs: shows candidate passages from TRAIN documents only,
excluding every public reference document and any document that quotes a public reference passage."""
import json, sys, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh.corpus import load_documents, load_splits, load_chunks, read_jsonl
from vaidh.paths import DATA
from vaidh.search import SearchEngine


def forbidden_docs():
    """public eval references + documents that quote their text (leak guard)."""
    docs = load_documents()
    refs = [p for r in read_jsonl(DATA / "evaluation" / "retrieval_reference_passages.jsonl") for p in r["relevant_passages"]]
    bad = {p["document_id"] for p in refs}
    for did, d in docs.items():
        for p in refs:
            probe = " ".join(p["exact_text"].split())[:120]
            if probe and probe in " ".join(d["text"].split()):
                bad.add(did)
    return bad


def train_docs():
    sp = load_splits(); bad = forbidden_docs()
    return [d for d, s in sp.items() if s["split"] == "train" and d not in bad]


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    q = sys.argv[1]; k = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    allowed = set(train_docs()); docs = load_documents()
    eng = SearchEngine()
    hits = [h for h in eng.search(q, "sparse", {}, 400) if h["document_id"] in allowed][:k]
    for h in hits:
        print(f"--- {h['chunk_id']} fam={docs[h['document_id']]['case_family_id']} [{h['start']}:{h['end']}] {h['title']} ({h['decision_date']})")
        print(h["text"][:900].replace("\n", " "))
    print(len(allowed), "allowed train docs")
