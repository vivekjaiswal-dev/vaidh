"""Tasks 2/3/5 evaluation on the ten public cases. Runs whatever models exist; writes outputs/search_eval.json.
Matching rule (fixed in vaidh/search.py before any comparison): passage = same document_id AND >=50% of the reference span covered;
document = same document_id after de-duplicating results by document; each reference counted once."""
import json, sys, io, time, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import numpy as np, psutil
from vaidh.paths import OUT, DATA, PACK
from vaidh.pipeline import load_queries, filters_of, make_engine, petition_question, graph_state, search_with_graph, rerank
from vaidh.onnx_models import available_rerankers
from vaidh.search import metrics_at_k
from vaidh.workspace import Registry, Workspace

proc = psutil.Process(os.getpid())
t0 = time.time(); eng = make_engine(); build_s = time.time() - t0
queries, refs = load_queries()
ws = Workspace("matter-a", Registry())
pet = ws.page_text("matter-a-petition", "v1", 1)[1]["text"]
queries["Q10"]["question"] = petition_question(pet)      # derived, then fixed for every method
print("Q10 derived question:", queries["Q10"]["question"])
methods = ["sparse"] + (["dense", "hybrid"] if eng.dense is not None else [])
print("methods:", methods, "| dense error:", eng.dense_error, "| engine build s %.1f | RSS MB %.0f" % (build_s, proc.memory_info().rss / 1e6))
res = {"coverage": eng.index_coverage(), "matching_rule": "passage: same document_id and >=50% of reference span covered; document: same document_id after de-dup; each reference once",
       "per_query": {}, "timing_ms": {}, "dense_error": eng.dense_error}
for qid, q in queries.items():
    f = filters_of(q)
    res["per_query"][qid] = {"question": q["question"], "filters": f, "n_refs": len(refs[qid]), "methods": {}}
    for m in methods:
        t = time.time(); hits = eng.search(q["question"], m, f, 20); ms = (time.time() - t) * 1000
        res["timing_ms"].setdefault(m, []).append(ms)
        res["per_query"][qid]["methods"][m] = {"passage": metrics_at_k(hits, refs[qid], 5, "passage"), "document": metrics_at_k(hits, refs[qid], 5, "document"),
                                               "top5_documents": list(dict.fromkeys(h["document_id"] for h in hits))[:5], "ms": ms}

def avg(m, level, key, qs=None):
    qs = qs or list(queries)
    return float(np.mean([res["per_query"][q]["methods"][m][level][key] for q in qs]))
print("\n== 10-case averages (passage level / document level)")
for m in methods:
    print(f"{m:7} passage R@5 {avg(m,'passage','recall'):.3f} MRR@5 {avg(m,'passage','mrr'):.3f} | doc R@5 {avg(m,'document','recall'):.3f} MRR@5 {avg(m,'document','mrr'):.3f} | mean latency {np.mean(res['timing_ms'][m]):.0f} ms")
res["averages"] = {m: {lv: {k: avg(m, lv, k) for k in ("recall", "mrr")} for lv in ("passage", "document")} for m in methods}

# ---------------- graph off / on (Q01, Q02, Q09)
gs = graph_state()
if gs:
    G, records, notes = gs
    base_m = "hybrid" if "hybrid" in methods else "sparse"
    res["graph"] = {"method": base_m, "records": records, "cases": {}}
    for qid in ("Q01", "Q02", "Q09"):
        q = queries[qid]; f = filters_of(q)
        off, _ = search_with_graph(eng, q["question"], base_m, f, 20, False, G)
        on, extra = search_with_graph(eng, q["question"], base_m, f, 20, True, G)
        res["graph"]["cases"][qid] = {"off": metrics_at_k(off, refs[qid], 5, "passage"), "on": metrics_at_k(on, refs[qid], 5, "passage"),
                                     "added": [{"document_id": e["document_id"], "via": e.get("via"), "blocked": e.get("blocked"), "reason": e.get("reason")} for e in extra]}
    for lab in ("off", "on"):
        res["graph"][f"avg_{lab}"] = {k: float(np.mean([c[lab][k] for c in res["graph"]["cases"].values()])) for k in ("recall", "mrr")}
    print("\n== graph (", base_m, ") off:", res["graph"]["avg_off"], " on:", res["graph"]["avg_on"])
    for qid, c in res["graph"]["cases"].items():
        print("  ", qid, "off", c["off"], "on", c["on"], [(a["document_id"][:12], a["via"], a["blocked"]) for a in c["added"]])

# ---------------- reranking (only with a Hybrid pool and frozen reranker files)
rr_cfgs = available_rerankers()
if "hybrid" in methods and rr_cfgs:
    res["rerank"] = {"pool_size": 20, "configs": rr_cfgs, "per_query": {}}
    for qid, q in queries.items():
        f = filters_of(q)
        pool = eng.search(q["question"], "hybrid", f, 20)          # same pool for every configuration; no reference passage is ever inserted
        entry = {"pool": len(pool), "hybrid": metrics_at_k(pool, refs[qid], 5, "passage")}
        for c in rr_cfgs:
            order = rerank(q["question"], pool, c)
            entry[c] = {**metrics_at_k(order, refs[qid], 5, "passage"), "ms": None}
        res["rerank"]["per_query"][qid] = entry
    res["rerank"]["averages"] = {name: {k: float(np.mean([e[name][k] for e in res["rerank"]["per_query"].values()])) for k in ("recall", "mrr")} for name in ["hybrid"] + rr_cfgs}
    print("\n== rerank 10-case averages:", json.dumps(res["rerank"]["averages"], indent=1))
else:
    print("\n(rerank comparison skipped: needs dense index + frozen reranker files from Colab)")
res["process_rss_mb"] = proc.memory_info().rss / 1e6
(OUT / "search_eval.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
print("saved outputs/search_eval.json | RSS MB", round(res["process_rss_mb"]))
