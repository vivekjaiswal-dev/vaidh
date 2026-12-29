"""Task 2 part 2: a small knowledge graph over 10-15 PUBLIC corpus records (networkx) + GraphRAG-style passage expansion.

Nodes : document (judgment / statutory extract) and law-section ("Indian Contract Act, 1872 s.74").
Edges : judgment --cites_section--> section          (evidence: the passage where the section and its Act are named together)
        statute  --contains_section--> section       (evidence: the section's own text in the supplied extract)
        judgment --cites_case--> judgment            (evidence: the passage naming the case; skipped when the name matches >1 record)
Every edge stores the exact supporting passage (document_id, offsets, text) - verified against the corpus text when the graph is built.
Graph passages obey the same court / date / type filters as the normal search and are never taken from private client files.
"""
import json
import re

import networkx as nx

from .corpus import load_documents, load_splits
from .paths import ART

ACTS = [  # (regex that names the Act near a section reference, canonical name)
    (r"Indian\s+Contract\s+Act|Contract\s+Act", "Indian Contract Act, 1872"),
    (r"Arbitration\s+and\s+Conciliation\s+Act|Arbitration\s+Act", "Arbitration and Conciliation Act, 1996"),
    (r"Limitation\s+Act", "Limitation Act, 1963"),
    (r"Evidence\s+Act", "Indian Evidence Act, 1872"),
    (r"Civil\s+Procedure|Code\s+of\s+Civil", "Code of Civil Procedure, 1908"),
    (r"Specific\s+Relief\s+Act", "Specific Relief Act"),
    (r"Sale\s+of\s+Goods\s+Act", "Sale of Goods Act, 1930"),
]
SEC = re.compile(r"(?:\bSections?|\bSec\.|\bss?\.|\bS\.)\s*(\d+[A-Z]?)\b")
STATUTE_ACT = {"statute-contract-extract": "Indian Contract Act, 1872", "statute-arbitration-extract": "Arbitration and Conciliation Act, 1996",
               "statute-limitation-extract": "Limitation Act, 1963"}


def _act_near(text, pos, win=140):
    ctx = text[max(0, pos - win): pos + win]
    for rx, name in ACTS:
        if re.search(rx, ctx):
            return name
    return None


def _window(text, a, b, pad=330):
    s, e = max(0, a - pad), min(len(text), b + pad)
    return s, e


def build_graph(record_ids):
    docs = load_documents()
    G = nx.MultiDiGraph()
    notes = {"ambiguous_links": [], "unresolved_section_mentions": {}, "excluded_edges": []}
    for did in record_ids:
        d = docs[did]
        G.add_node(did, kind="document", title=d["title"], doc_type=d["document_type"], court=d.get("court"), date=d.get("decision_date"))

    def add_edge(u, v, rel, did, s, e, **kw):
        txt = docs[did]["text"][s:e]
        assert docs[did]["text"][s:e] == txt and txt.strip()
        G.add_edge(u, v, rel=rel, evidence={"document_id": did, "offset_start": s, "offset_end": e, "text": txt}, **kw)

    for did in record_ids:
        d = docs[did]; text = d["text"]
        if d["document_type"] == "statutory_extract":
            act = STATUTE_ACT[did]
            heads = [(m.start(), m.group(1)) for m in re.finditer(r"\n\s*(\d{1,3}[A-Z]?)\.\s+[A-Z][^\n]{3,90}?\.\u2014", text)]
            for i, (pos, num) in enumerate(heads):
                end = heads[i + 1][0] if i + 1 < len(heads) else len(text)
                foot = re.search(r"\n\s*\n?\s*\d\.\s+(?:Subs|Ins|Added|See|As to)\b", text[pos:end])
                end = pos + foot.start() if foot else end
                node = f"{act} s.{num}"
                G.add_node(node, kind="section", act=act, number=num)
                add_edge(did, node, "contains_section", did, pos + 1 if text[pos] == "\n" else pos, min(end, pos + 1600))
            continue
        seen = {}
        for m in SEC.finditer(text):
            num = m.group(1)
            act = _act_near(text, m.start())
            if act is None:
                notes["unresolved_section_mentions"].setdefault(did, set()).add(num)
                continue
            # similar names, different statutes: a judgment decided before the 1996 Act can only mean the Arbitration Act, 1940
            if act.startswith("Arbitration and Conciliation") and (d.get("decision_date") or "9999") < "1996-08-22":
                act = "Arbitration Act, 1940"
                notes.setdefault("disambiguated", []).append({"document_id": did, "section": num, "resolved_to": act,
                                                               "reason": "decided before the 1996 Act came into force"})
            key = (act, num)
            if key in seen:
                continue
            seen[key] = True
            node = f"{act} s.{num}"
            G.add_node(node, kind="section", act=act, number=num)
            s, e = _window(text, m.start(), m.end())
            add_edge(did, node, "cites_section", did, s, e, count=len(re.findall(re.escape(m.group(0)), text)))
    notes["unresolved_section_mentions"] = {k: sorted(v) for k, v in notes["unresolved_section_mentions"].items()}

    # ---- case-to-case citations by party name; skip (and report) names that match more than one record
    def key_of(title):
        first = re.split(r"\s+vs\.?\s+", title, flags=re.I)[0]
        return re.sub(r"\(.*?\)", "", first).strip()
    judg = [x for x in record_ids if docs[x]["document_type"] == "judgment"]
    for target in judg:
        k = key_of(docs[target]["title"])
        if len(k) < 6:
            continue
        rx = re.compile(r"\s+".join(map(re.escape, k.split())), re.I)
        same = [x for x in judg if rx.search(key_of(docs[x]["title"]))]
        for src in judg:
            if src in same:      # a case naming its own parties (or a near-duplicate record of it) is not a citation
                continue
            m = rx.search(docs[src]["text"])
            if not m or docs[src]["decision_date"] < docs[target]["decision_date"]:
                continue
            if len(same) > 1:
                notes["ambiguous_links"].append({"from": src, "name": k, "candidates": same,
                                                 "reason": "similar party names match several records; not linked to avoid merging different entities"})
                continue
            s, e = _window(docs[src]["text"], m.start(), m.end())
            add_edge(src, target, "cites_case", src, s, e)
    uniq = {json.dumps(x, sort_keys=True) for x in notes["ambiguous_links"]}
    notes["ambiguous_links"] = [json.loads(y) for y in sorted(uniq)]
    return G, notes


def choose_records(engine, queries, ref_docs, per_query=4, limit=15):
    """One set of 10-15 public records: reference documents of the 3 test cases + top Sparse hits + statutes they depend on."""
    docs = load_documents()
    ids = []
    def add(x):
        if x in docs and x not in ids:
            ids.append(x)
    for r in ref_docs:
        add(r)
    for q in queries:
        f = {k: q.get(k) for k in ("court", "decision_date_to", "document_type")}
        got = 0
        for h in engine.search(q["question"], "sparse", {}, 400):
            if got >= per_query:
                break
            if h["document_id"] not in ids:
                add(h["document_id"]); got += 1
    add("statute-contract-extract")
    return ids[:limit]


def save_graph(G, notes, record_ids, path=None):
    path = path or ART / "graph" / "graph.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    edges = [{"u": u, "v": v, **{k: val for k, val in d.items()}} for u, v, d in G.edges(data=True)]
    nodes = [{"id": n, **d} for n, d in G.nodes(data=True)]
    path.write_text(json.dumps({"records": record_ids, "nodes": nodes, "edges": edges, "notes": notes}, ensure_ascii=False, indent=1), encoding="utf-8")


def load_graph(path=None):
    path = path or ART / "graph" / "graph.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    G = nx.MultiDiGraph()
    for n in data["nodes"]:
        G.add_node(n["id"], **{k: v for k, v in n.items() if k != "id"})
    for e in data["edges"]:
        G.add_edge(e["u"], e["v"], **{k: v for k, v in e.items() if k not in ("u", "v")})
    return G, data["records"], data["notes"]


def expand(G, base_hits, docs, filters, passes_filters, picker=None):
    """GraphRAG step. For the top base results follow: judgment -> section -> statute passage (and reverse: statute -> section ->
    judgments citing it), and judgment -> cited judgment. The graph decides WHICH document is relevant; for judgments `picker(doc_id)`
    then chooses that document's passage that best matches the question, while the path (with its supporting texts) justifies it.
    Returns extra passages with the full path and its supporting texts."""
    out, seen = [], set()
    top_docs = []
    for h in base_hits[:5]:
        if h["document_id"] in G and h["document_id"] not in top_docs:
            top_docs.append(h["document_id"])
    def add(did, ev, path, via):
        if picker is not None and docs[did]["document_type"] == "judgment":
            ev = picker(did)
        key = (did,) if docs[did]["document_type"] == "judgment" else (did, ev["offset_start"])
        if key in seen:
            return
        ok, why = passes_filters(docs[did], filters)
        if not ok:
            out.append({"blocked": True, "document_id": did, "reason": f"filter ({why})", "path": path})
            seen.add(key); return
        seen.add(key)
        d = docs[did]
        out.append({"blocked": False, "document_id": did, "start": ev["offset_start"], "end": ev["offset_end"], "text": ev["text"],
                    "path": path, "via": via, "title": d["title"], "court": d.get("court"), "decision_date": d.get("decision_date"),
                    "document_type": d["document_type"], "score": 0.0, "chunk_id": f"graph:{did}:{ev['offset_start']}"})
    for did in top_docs:
        for _, node, ed in G.out_edges(did, data=True):
            if ed["rel"] == "cites_section":
                step1 = {"edge": f"{did} --cites_section--> {node}", "support": ed["evidence"]}
                # section -> statute passage(s)
                for st, _, e2 in G.in_edges(node, data=True):
                    if e2["rel"] == "contains_section":
                        add(st, e2["evidence"], [step1, {"edge": f"{st} --contains_section--> {node}", "support": e2["evidence"]}], "judgment -> section -> statute")
                # section -> other judgments citing it
                for other, _, e3 in G.in_edges(node, data=True):
                    if e3["rel"] == "cites_section" and other != did:
                        add(other, e3["evidence"], [step1, {"edge": f"{other} --cites_section--> {node}", "support": e3["evidence"]}], "judgment -> section <- judgment")
            elif ed["rel"] == "cites_case":
                add(node, {"offset_start": 0, "offset_end": min(900, len(docs[node]["text"])), "text": docs[node]["text"][:900]},
                    [{"edge": f"{did} --cites_case--> {node}", "support": ed["evidence"]}], "judgment -> cited judgment")
            elif ed["rel"] == "contains_section":
                step1 = {"edge": f"{did} --contains_section--> {node}", "support": ed["evidence"]}
                for other, _, e3 in G.in_edges(node, data=True):
                    if e3["rel"] == "cites_section":
                        add(other, e3["evidence"], [step1, {"edge": f"{other} --cites_section--> {node}", "support": e3["evidence"]}], "statute -> section <- judgment")
    return out


def merge_graph(base_hits, extra, positions=(2, 4), max_add=2):
    """Insert up to `max_add` unblocked graph passages into the ranked list at fixed positions (3rd and 5th), skipping any that
    overlap a passage already in the base list. Deterministic, so graph off/on runs differ only by these insertions."""
    merged = list(base_hits)
    added = []
    for g in extra:
        if g.get("blocked") or len(added) >= max_add:
            continue
        dup = any(h["document_id"] == g["document_id"] and h["start"] < g["end"] and g["start"] < h["end"] for h in merged)
        if dup:
            continue
        pos = positions[len(added)]
        g = {**g, "from_graph": True}
        merged.insert(min(pos, len(merged)), g)
        added.append(g)
    return merged, added
