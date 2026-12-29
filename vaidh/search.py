"""Sparse (BM25), Dense (ONNX embeddings built in Colab) and Hybrid (RRF) search, with filters + metrics."""
import json
import re
import time

import numpy as np
from rank_bm25 import BM25Okapi

from .corpus import load_chunks, load_documents, coverage
from .paths import ART

_TOK = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
STOP = set("a an and are as at be been being but by can do does for from had has have how if in into is it its of on or "
           "that the their there these this those to was were what when where which who whom why will with would not "
           "than then them they any all may must shall such other".split())


def tokenize(text):
    return [t for t in _TOK.findall(text.lower()) if t not in STOP]


# ------------------------------------------------------------------ filters
def passes_filters(doc, f):
    """Strict filtering: when a filter is set, a document lacking that metadata is excluded
    (and the reason is reported). A null filter means no restriction."""
    if f.get("court") and doc.get("court") != f["court"]:
        return False, "court_mismatch_or_missing" if not doc.get("court") else "court_mismatch"
    if f.get("document_type") and doc.get("document_type") != f["document_type"]:
        return False, "type_mismatch"
    dt = doc.get("decision_date")
    if f.get("decision_date_to"):
        if not dt:
            return False, "date_missing"
        if dt > f["decision_date_to"]:
            return False, "later_than_cutoff"
    if f.get("decision_date_from"):
        if not dt:
            return False, "date_missing"
        if dt < f["decision_date_from"]:
            return False, "earlier_than_start"
    return True, ""


class FastBM25:
    """Same BM25Okapi scores as rank_bm25, but each (passage, term) weight is precomputed once into a sparse CSC matrix, so a query
    is a column-sum instead of a Python loop over every passage's term dict. Verified identical in scripts/perf_report.py."""
    def __init__(self, bm25):
        import scipy.sparse as sp
        self.vocab = {t: i for i, t in enumerate(bm25.idf)}
        k1, b, avgdl = bm25.k1, bm25.b, bm25.avgdl
        rows, cols, vals = [], [], []
        for r, (freqs, dl) in enumerate(zip(bm25.doc_freqs, bm25.doc_len)):
            norm = k1 * (1 - b + b * dl / avgdl)
            for t, f in freqs.items():
                rows.append(r); cols.append(self.vocab[t]); vals.append(bm25.idf[t] * f * (k1 + 1) / (f + norm))
        self.W = sp.csc_matrix((vals, (rows, cols)), shape=(len(bm25.doc_len), len(self.vocab)), dtype=np.float32)

    def get_scores(self, tokens):
        ids = [self.vocab[t] for t in tokens if t in self.vocab]
        if not ids:
            return np.zeros(self.W.shape[0], dtype=np.float32)
        out = np.zeros(self.W.shape[0], dtype=np.float32)
        for i in ids:                      # duplicates count, as in rank_bm25
            s, e = self.W.indptr[i], self.W.indptr[i + 1]
            out[self.W.indices[s:e]] += self.W.data[s:e]
        return out


class SearchEngine:
    def __init__(self, dense=None, fast=True):
        self.docs = load_documents()
        self.chunks = load_chunks()
        self.cid = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        t0 = time.time()
        self.bm25_ref = BM25Okapi([tokenize(c["text"]) for c in self.chunks], k1=1.2, b=0.75)
        self.bm25 = FastBM25(self.bm25_ref) if fast else self.bm25_ref
        self.fast = fast
        self.sparse_build_s = time.time() - t0
        self.dense = dense  # DenseIndex or None
        self._allowed_cache = {}
        self.doc_chunks = {}
        for i, c in enumerate(self.chunks):
            self.doc_chunks.setdefault(c["document_id"], []).append(i)

    def best_passage_in(self, document_id, question):
        """Highest BM25 passage of one document for the question (used by the graph step)."""
        s = np.asarray(self.bm25.get_scores(tokenize(question)))
        idx = self.doc_chunks[document_id]
        i = max(idx, key=lambda j: s[j])
        c = self.chunks[i]
        return {"offset_start": c["start"], "offset_end": c["end"], "text": c["text"]}

    # ---- coverage shown in the UI
    def index_coverage(self):
        cov = coverage()
        seen = {c["document_id"] for c in self.chunks}
        words = sum(len(self.docs[d]["text"].split()) for d in seen)
        out = {"corpus": cov, "sparse": {"records": len(seen), "words": words, "passages": len(self.chunks)}}
        if self.dense is not None:
            out["dense"] = self.dense.coverage()
        return out

    def _mask(self, filters):
        key = json.dumps(filters, sort_keys=True)
        if key in self._allowed_cache:
            return self._allowed_cache[key]
        ok_docs, excl = set(), {}
        for did, d in self.docs.items():
            ok, why = passes_filters(d, filters)
            if ok:
                ok_docs.add(did)
            else:
                excl[did] = why
        mask = np.array([c["document_id"] in ok_docs for c in self.chunks])
        self._allowed_cache[key] = (mask, excl)
        return mask, excl

    # ---- rankers (each returns list of (chunk_index, score) best first)
    def sparse(self, q, filters, k=100):
        mask, _ = self._mask(filters)
        s = np.asarray(self.bm25.get_scores(tokenize(q)))
        s = np.where(mask, s, -1e9)
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx if s[i] > -1e8 and s[i] > 0]

    def dense_rank(self, q, filters, k=100):
        if self.dense is None:
            raise RuntimeError("dense index not available (build it in Colab: see colab/01_dense_and_reranker.ipynb)")
        mask, _ = self._mask(filters)
        s = self.dense.scores(q)
        s = np.where(mask, s, -1e9)
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx if s[i] > -1e8]

    def hybrid(self, q, filters, k=100, rrf_k=60, w_sparse=1.0, w_dense=1.0, depth=100):
        """Reciprocal-rank fusion of the two full ranked lists (Cormack et al. 2009)."""
        fused = {}
        for w, lst in ((w_sparse, self.sparse(q, filters, depth)),
                       (w_dense, self.dense_rank(q, filters, depth) if self.dense is not None else [])):
            for r, (i, _) in enumerate(lst):
                fused[i] = fused.get(i, 0.0) + w / (rrf_k + r + 1)
        order = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [(i, s) for i, s in order]

    def search(self, q, method="hybrid", filters=None, k=20):
        filters = filters or {}
        fn = {"sparse": self.sparse, "dense": self.dense_rank, "hybrid": self.hybrid}[method]
        res = fn(q, filters, k)
        return [self.hit(i, s) for i, s in res]

    def hit(self, i, score):
        c = self.chunks[i]
        d = self.docs[c["document_id"]]
        return {"chunk_id": c["chunk_id"], "document_id": c["document_id"], "start": c["start"], "end": c["end"],
                "text": c["text"], "score": score, "title": d.get("title"), "court": d.get("court"),
                "decision_date": d.get("decision_date"), "document_type": d.get("document_type")}

    def excluded_by_filters(self, filters):
        _, excl = self._mask(filters or {})
        return excl


# ------------------------------------------------------------------ evaluation
# Matching rule (fixed before any comparison):
#   document level : retrieved document_id == reference document_id (results de-duplicated by document first)
#   passage level  : same document_id (hence same text_sha256 / text version) AND
#                    overlap_chars / reference_span_chars >= 0.5  (each reference counted once)
OVERLAP_THRESHOLD = 0.5


def overlap_frac(hit, ref):
    lo, hi = max(hit["start"], ref["offset_start"]), min(hit["end"], ref["offset_end"])
    return max(0, hi - lo) / max(1, ref["offset_end"] - ref["offset_start"])


def passage_matches(hit, ref):
    return hit["document_id"] == ref["document_id"] and overlap_frac(hit, ref) >= OVERLAP_THRESHOLD


def metrics_at_k(hits, refs, k=5, level="passage"):
    """Recall@k and MRR@k. level='document' dedups by document_id before cutting to k."""
    if level == "document":
        seen, top = set(), []
        for h in hits:
            if h["document_id"] not in seen:
                seen.add(h["document_id"]); top.append(h)
        top = top[:k]
        ref_ids = list({r["document_id"] for r in refs})
        found = [d for d in ref_ids if any(h["document_id"] == d for h in top)]
        rr = next((1.0 / (p + 1) for p, h in enumerate(top) if h["document_id"] in ref_ids), 0.0)
        return {"recall": len(found) / max(1, len(ref_ids)), "mrr": rr, "n_refs": len(ref_ids)}
    top = hits[:k]
    found = [i for i, r in enumerate(refs) if any(passage_matches(h, r) for h in top)]
    rr = next((1.0 / (p + 1) for p, h in enumerate(top) if any(passage_matches(h, r) for r in refs)), 0.0)
    return {"recall": len(found) / max(1, len(refs)), "mrr": rr, "n_refs": len(refs)}
