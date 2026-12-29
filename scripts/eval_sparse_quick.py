import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh.corpus import read_jsonl, load_chunks, coverage
from vaidh.paths import DATA
from vaidh.search import SearchEngine, metrics_at_k

t = time.time(); ch = load_chunks(); print("chunks", len(ch), "in", round(time.time() - t, 1), "s", coverage())
eng = SearchEngine(); print("bm25 build s", round(eng.sparse_build_s, 1))
queries = {q["query_id"]: q for q in read_jsonl(DATA / "evaluation" / "retrieval_queries.jsonl")}
refs = {r["query_id"]: r["relevant_passages"] for r in read_jsonl(DATA / "evaluation" / "retrieval_reference_passages.jsonl")}
for qid, q in queries.items():
    if qid == "Q10":
        continue
    f = {k: q.get(k) for k in ("court", "decision_date_to", "document_type")}
    hits = eng.search(q["question"], "sparse", f, 20)
    m = metrics_at_k(hits, refs[qid], 5, "passage"); d = metrics_at_k(hits, refs[qid], 5, "document")
    print(qid, "refs", m["n_refs"], "passage R@5 %.2f MRR@5 %.2f | doc R@5 %.2f MRR@5 %.2f" % (m["recall"], m["mrr"], d["recall"], d["mrr"]))
