"""Builds the public-record knowledge graph for the three graph tests (Q01, Q02, Q09) and prints its edges and ambiguity notes."""
import json, sys, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from vaidh.corpus import read_jsonl, load_documents
from vaidh.graph import build_graph, choose_records, save_graph
from vaidh.paths import DATA, OUT
from vaidh.search import SearchEngine

GRAPH_TESTS = ["Q01", "Q02", "Q09"]
queries = {q["query_id"]: q for q in read_jsonl(DATA / "evaluation" / "retrieval_queries.jsonl")}
refs = {r["query_id"]: r["relevant_passages"] for r in read_jsonl(DATA / "evaluation" / "retrieval_reference_passages.jsonl")}
eng = SearchEngine()
ref_docs = []
for q in GRAPH_TESTS:
    for p in refs[q]:
        if p["document_id"] not in ref_docs:
            ref_docs.append(p["document_id"])
# the second Maula Bux record is the similar-name trap: include it so the graph has to keep the two entities apart
records = choose_records(eng, [queries[q] for q in GRAPH_TESTS], ref_docs + ["sc-26aa2adfaf277f30"], per_query=3, limit=15)
G, notes = build_graph(records)
save_graph(G, notes, records)
docs = load_documents()
print(len(records), "records:")
for r in records:
    print("  ", r, "|", docs[r]["title"][:55], "|", docs[r]["document_type"], docs[r]["decision_date"])
print("nodes", G.number_of_nodes(), "edges", G.number_of_edges())
for u, v, d in G.edges(data=True):
    print(f"  {d['rel']:17} {docs[u]['title'][:28] if u in docs else u} -> {docs[v]['title'][:28] if v in docs else v} | support[{d['evidence']['offset_start']}:{d['evidence']['offset_end']}]")
print("ambiguous:", json.dumps(notes["ambiguous_links"], indent=1)[:1200])
print("unresolved section mentions:", notes["unresolved_section_mentions"])
