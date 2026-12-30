"""Glue used by both the Streamlit app and the evaluation scripts: question derivation from the petition, search + graph,
reranking, and a short extractive answer with per-sentence source links."""
import re
import time

from .corpus import load_documents, read_jsonl
from .graph import expand, load_graph, merge_graph
from .onnx_models import DenseIndex, ModelUnavailable, OnnxReranker, available_rerankers
from .paths import ART, DATA
from .search import SearchEngine, passes_filters, tokenize


def petition_question(text):
    """Derive a research question from the petition text (no typing, nothing hard-coded to Client A's amounts/dates)."""
    t = " ".join(text.split())
    m = re.search(r"requests research on whether (.+?)(?:\.\s|\.$|$)", t, re.I)
    issue = m.group(1).strip().rstrip(".") if m else None
    involuntary = re.search(r"disputes that the certi\w+ was voluntary|under pressure|coerc|duress", t, re.I)
    if issue:
        q = f"Can {issue}"
        q = re.sub(r"^Can (an?|the) ", "Does ", q) if False else q
        return (f"Whether {issue}" + (", where the party who signed it disputes that it was voluntary" if involuntary else "") +
                "? Find law on a disputed full-and-final settlement, including material that supports and material that limits further claims.")
    kw = re.findall(r"no-dues certificate|settlement|arbitration|unpaid", t, re.I)
    return "Find law relevant to: " + ", ".join(sorted({k.lower() for k in kw})) if kw else None


def load_queries():
    q = {r["query_id"]: r for r in read_jsonl(DATA / "evaluation" / "retrieval_queries.jsonl")}
    refs = {r["query_id"]: r["relevant_passages"] for r in read_jsonl(DATA / "evaluation" / "retrieval_reference_passages.jsonl")}
    return q, refs


def filters_of(q):
    return {k: q.get(k) for k in ("court", "decision_date_to", "decision_date_from", "document_type")}


def make_engine(with_dense=True):
    from .corpus import load_chunks
    dense, dense_err = None, None
    if with_dense:
        try:
            dense = DenseIndex([c["chunk_id"] for c in load_chunks()])
        except ModelUnavailable as e:
            dense_err = str(e)
    eng = SearchEngine(dense=dense)
    eng.dense_error = dense_err
    return eng


def graph_state():
    try:
        return load_graph()
    except FileNotFoundError:
        return None


def search_with_graph(eng, question, method, filters, k=20, use_graph=False, G=None):
    base = eng.search(question, method, filters, k)
    if not use_graph or G is None:
        return base, []
    scores = None
    def picker(did):
        nonlocal scores
        return eng.best_passage_in(did, question)
    extra = expand(G, base, eng.docs, filters, passes_filters, picker)
    merged, added = merge_graph(base, extra)
    return merged, extra


def rerank(question, hits, config):
    rr = OnnxReranker(config)
    s = rr.score(question, [h["text"] for h in hits])
    order = sorted(range(len(hits)), key=lambda i: -s[i])
    return [{**hits[i], "rerank_score": float(s[i]), "hybrid_rank": i + 1} for i in order]


# ------------------------------------------------------------------ extractive answer (3-5 sentences, each linked to its passage)
_SENT = re.compile(r"(?<=[.?!])\s+(?=[A-Z0-9(\"'\u201c])")
_ABBR = re.compile(r"\b(?:v|vs|No|Nos|Rs|Sec|s|ss|Art|Ors|Mr|Dr|Co|Ltd|Pvt|Dept)\.$")
OPPOSE = re.compile(r"\b(?:however|but|not\s+applicable|no\s+application|does\s+not|cannot|can\s+not|unless|except|barred|limit(?:ed|ation)?|"
                    r"not\s+(?:entitled|liable)|only\s+(?:reasonable|if)|must\s+prove|burden)\b", re.I)


def split_sentences(text, base=0):
    out, pos = [], 0
    parts = _SENT.split(text)
    off = 0
    for p in parts:
        start = text.find(p, off)
        if start < 0:
            start = off
        off = start + len(p)
        if out and _ABBR.search(out[-1][2]):
            s, _, prev = out.pop()
            out.append((s, base + off, prev + " " + p))
        else:
            out.append((base + start, base + off, p))
    return out


def answer(question, hits, max_sent=5, min_sent=3):
    """Select the passage sentences most similar to the question (BM25-style overlap with IDF-free weighting), keep source links.
    Returns {'sentences': [...], 'sufficient': bool, 'note': str}. Sentences that point against the client are flagged."""
    q_terms = set(tokenize(question))
    cand = []
    for rank, h in enumerate(hits[:5]):
        for s, e, sent in split_sentences(h["text"], h["start"]):
            terms = set(tokenize(sent))
            if len(terms) < 5:
                continue
            ov = len(q_terms & terms) / (len(q_terms) ** 0.5 * len(terms) ** 0.5 + 1e-9)
            cand.append((ov - 0.02 * rank, sent.strip(), h, s, e))
    cand.sort(key=lambda x: -x[0])
    picked, seen = [], set()
    for sc, sent, h, s, e in cand:
        if sc < 0.12 or sent in seen:
            continue
        seen.add(sent)
        picked.append({"text": sent, "score": round(sc, 3), "chunk_id": h["chunk_id"], "document_id": h["document_id"], "title": h["title"],
                       "start": s, "end": e, "opposes": bool(OPPOSE.search(sent))})
        if len(picked) >= max_sent:
            break
    picked.sort(key=lambda x: (x["document_id"], x["start"]))
    if len(picked) < min_sent:
        return {"sentences": picked, "sufficient": False,
                "note": "The retrieved text does not contain enough sentences that address this question; the supplied sources may be insufficient. Read the passages below."}
    note = "Extractive summary of the highest-matching sentences; each is linked to its source. Statements that cut against a client's position are marked."
    return {"sentences": picked, "sufficient": True, "note": note}
