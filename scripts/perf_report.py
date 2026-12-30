"""Task 5 optimisation experiment (one change): rank_bm25 loop  ->  precomputed sparse BM25 matrix (vaidh.search.FastBM25).
Same 10 public requests x 5 repeats on the same machine; reports quality equality, latency, build time and memory; plus the effect of the
client-scoped result cache on a repeated request. Writes outputs/perf.json."""
import json, sys, io, time, os, gc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import numpy as np, psutil
from vaidh.paths import OUT
from vaidh.pipeline import load_queries, filters_of
from vaidh.search import SearchEngine, tokenize, metrics_at_k

proc = psutil.Process(os.getpid())
queries, refs = load_queries()
queries["Q10"]["question"] = "disputed no-dues certificate payment claims arbitration voluntary settlement"   # fixed text for timing only
res = {}
for label, fast in (("before_rank_bm25_loop", False), ("after_sparse_matrix", True)):
    gc.collect(); rss0 = proc.memory_info().rss
    t = time.time(); eng = SearchEngine(fast=fast); build = time.time() - t
    rss1 = proc.memory_info().rss
    times, tops, scores, mets = [], {}, {}, []
    for rep in range(5):
        for qid, q in queries.items():
            f = filters_of(q)
            t = time.perf_counter(); hits = eng.search(q["question"], "sparse", f, 20); times.append((time.perf_counter() - t) * 1000)
            if rep == 0:
                tops[qid] = [h["chunk_id"] for h in hits[:5]]; mets.append(metrics_at_k(hits, refs[qid], 5, "passage")["mrr"])
                scores[qid] = [round(h["score"], 4) for h in hits[:5]]
    res[label] = {"build_s": build, "ms_per_query_mean": float(np.mean(times)), "ms_per_query_p95": float(np.percentile(times, 95)), "n_requests": len(times),
                  "rss_mb_after_build": rss1 / 1e6, "rss_delta_mb": (rss1 - rss0) / 1e6, "mrr5_passage_10_cases": float(np.mean(mets)), "_tops": tops, "_scores": scores}
    del eng
same = res["before_rank_bm25_loop"]["_tops"] == res["after_sparse_matrix"]["_tops"]
maxdiff = max(abs(a - b) for q in queries for a, b in zip(res["before_rank_bm25_loop"]["_scores"][q], res["after_sparse_matrix"]["_scores"][q]))
for k in res:
    res[k].pop("_tops"); res[k].pop("_scores")
res["quality"] = {"identical_top5_chunk_ids_all_10_cases": same, "max_abs_score_diff_top5": maxdiff}
# cache effect (client-scoped, keyed by matter + task + request + document versions)
from vaidh.workspace import Registry, Workspace
ws = Workspace("matter-a", Registry()); eng = SearchEngine()
payload = {"q": queries["Q01"]["question"], "method": "sparse"}
t = time.perf_counter(); r = eng.search(payload["q"], "sparse", filters_of(queries["Q01"]), 20); cold = (time.perf_counter() - t) * 1000
ws.cache_put("search", payload, [h["chunk_id"] for h in r], versions=("v2",))
t = time.perf_counter(); hit = ws.cache_get("search", payload, versions=("v2",)); warm = (time.perf_counter() - t) * 1000
miss = ws.cache_get("search", payload, versions=("v1",))         # a different document version must NOT hit
other = Workspace("matter-b", ws.reg).cache_get("search", payload, versions=("v2",))   # another client must NOT hit
res["cache"] = {"cold_ms": cold, "warm_ms": warm, "hit": hit is not None, "other_version_hit": miss is not None, "other_client_hit": other is not None}
(OUT / "perf.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
