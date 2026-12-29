"""Vaidh - local evidence workspace for lawyers.  Run:  streamlit run app.py   (no login, no paid API, no GPU)."""
import base64
import json
import time
from pathlib import Path

import streamlit as st

from vaidh.corpus import load_documents
from vaidh.fetch_models import ensure_models
from vaidh.extract import extract_entities, extract_page, render_page_png, sentences
from vaidh.meeting_data import build_inputs, classification_report, label_schema, load_split
from vaidh.minutes import build_minutes, minutes_markdown
from vaidh.onnx_models import ModelUnavailable, OnnxRoleClassifier, available_rerankers
from vaidh.paths import OUT, PACK
from vaidh.pipeline import (answer, filters_of, graph_state, load_queries, make_engine, petition_question, rerank, search_with_graph)
from vaidh.review import compare_documents, run_claim, score_claim_checks
from vaidh.workspace import Registry, Workspace

st.set_page_config(page_title="Vaidh", layout="wide")

with st.spinner("First start: downloading models (about a minute)..."):
    ensure_models()


@st.cache_resource(show_spinner="Building indexes (first run only)...")
def engine():
    return make_engine()


@st.cache_resource
def registry():
    return Registry()


def ws_for(matter):
    return Workspace(matter, registry())


eng = engine()
reg = registry()
queries, refs = load_queries()

# ------------------------------------------------------------------ sidebar: client switch + coverage
st.sidebar.title("Vaidh")
matter = st.sidebar.selectbox("Working for", ["matter-a", "matter-b"], format_func=lambda m: {"matter-a": "Client A", "matter-b": "Client B"}[m])
if st.session_state.get("matter") != matter:      # switching client clears everything that could carry the other client's text
    for k in [k for k in st.session_state if k not in ("matter",)]:
        del st.session_state[k]
    st.session_state["matter"] = matter
ws = ws_for(matter)
cov = eng.index_coverage()
st.sidebar.metric("Public records indexed (Sparse)", f"{cov['sparse']['records']} of {cov['corpus']['records']}",
                  f"{cov['sparse']['words']:,} words / {cov['sparse']['passages']:,} passages")
st.sidebar.caption("Dense index: " + ("ready" if eng.dense is not None else "not built (needs the Colab step) - Sparse only"))
st.sidebar.caption("Rerankers: " + (", ".join(available_rerankers()) or "none yet"))
st.sidebar.caption("Graph: " + ("loaded" if graph_state() else "not built"))

tabs = st.tabs(["1 Documents", "2 Search & answer", "3 Reranker", "4 Evidence review", "5 Meetings", "6 Dependability"])

# ================================================================== 1 Documents
with tabs[0]:
    st.subheader("Files -> text -> entities")
    docs_here = ws.documents()
    shared_pages = [("statute-contract-source-hi", "download-snapshot", 2), ("statute-contract-extract-source", "download-snapshot", 31),
                    ("controlled-ocr-en", "v1", 1), ("controlled-ocr-hi", "v1", 1)]
    rows = [{"file": r["path"].split("/")[-1], "document": r["document_id"], "version": r["version_id"], "scope": ("shared" if r["matter_id"] == "shared" else "Client " + r["matter_id"][-1].upper()),
             "language": r["language"], "sha256": r["sha256"][:12]} for r in reg.records if r["matter_id"] in (matter, "shared")]
    st.dataframe(rows, use_container_width=True, hide_index=True)
    choice = st.selectbox("Open a file", [f"{r['document_id']} @ {r['version_id']}" for r in reg.records if r["matter_id"] in (matter, "shared")])
    did, vid = [x.strip() for x in choice.split("@")]
    rec, page = ws.page_text(did, vid, 1) if not did.startswith("statute-contract-extract-source") else ws.page_text(did, vid, 31)
    pno = 31 if did.startswith("statute-contract-extract-source") else (2 if did == "statute-contract-source-hi" else 1)
    c1, c2 = st.columns(2)
    with c1:
        st.caption(f"method: **{page['method']}** | quality: {page['quality']['reason']}" + (f" | switched because {page.get('switched_because')}" if page.get("switched_because") else ""))
        if page["method"] == "failed":
            st.error(page["error"])
        else:
            ents = extract_entities(page["text"], source=f"{did}@{vid}")
            st.write("**Entities** (click one to see its source sentence and the page)")
            sel = st.radio("entity", [f"{e['label']}: {e['text']}  [{e['start']}:{e['end']}]" for e in ents], label_visibility="collapsed") if ents else None
            if ents and sel:
                e = ents[[f"{x['label']}: {x['text']}  [{x['start']}:{x['end']}]" for x in ents].index(sel)]
                sent = next((t for s, en, t in sentences(page["text"]) if s <= e["start"] < en), page["text"][max(0, e["start"] - 80):e["end"] + 80])
                st.info(f"Source sentence: {sent}")
                st.session_state["hl"] = sent
        st.text_area("Extracted text", page["text"], height=220)
    with c2:
        try:
            st.image(render_page_png(PACK / rec["path"], pno, highlight=st.session_state.get("hl")), caption=f"{rec['path']} page {pno}")
        except Exception as ex:
            st.warning(f"cannot render page: {ex}")
    st.divider()
    st.write("**Upload a file** - identical files are recognised by content, corrected copies become a new version, and the original stays available.")
    up = st.file_uploader("PDF", type=["pdf"])
    if up:
        st.json(reg.classify_upload(up.name, up.getvalue(), matter))

# ================================================================== 2 Search & answer
with tabs[1]:
    st.subheader("Search the public corpus")
    methods = ["sparse"] + (["dense", "hybrid"] if eng.dense is not None else [])
    pet = ws.page_text("matter-a-petition", "v1", 1)[1]["text"] if matter == "matter-a" else None
    c1, c2 = st.columns([3, 1])
    mode = c1.radio("Question from", ["Type a question"] + (["Derive from the Client A petition"] if pet else []), horizontal=True)
    method = c2.selectbox("Method", methods, index=len(methods) - 1)
    qtext = st.text_area("Question", petition_question(pet) if mode.startswith("Derive") else "", height=80)
    f1, f2, f3, f4 = st.columns(4)
    court = f1.selectbox("Court", [None, "Supreme Court of India"], format_func=lambda x: x or "(no filter)")
    dto = f2.text_input("Decided on or before (YYYY-MM-DD)", "")
    dfrom = f3.text_input("Decided on or after (YYYY-MM-DD)", "")
    dtype = f4.selectbox("Type", [None, "judgment", "statutory_extract"], format_func=lambda x: x or "(no filter)")
    flt = {"court": court, "decision_date_to": dto or None, "decision_date_from": dfrom or None, "document_type": dtype}
    G = graph_state()
    use_graph = st.checkbox("Use the knowledge graph", value=False, disabled=G is None)
    use_rr = st.selectbox("Rerank the top 20", ["off"] + available_rerankers())
    if st.button("Search", type="primary") and qtext.strip():
        t = time.time()
        hits, extra = search_with_graph(eng, qtext, method, flt, 20, use_graph, G[0] if G else None)
        if use_rr != "off":
            hits = rerank(qtext, hits[:20], use_rr)
        st.session_state["res"] = {"q": qtext, "hits": hits, "extra": extra, "ms": (time.time() - t) * 1000, "filters": flt}
    R = st.session_state.get("res")
    if R:
        ex = eng.excluded_by_filters(R["filters"])
        from collections import Counter
        why = dict(Counter(ex.values()))
        active = {k: v for k, v in R["filters"].items() if v} or "none"
        st.caption(f"{R['ms']:.0f} ms | active filters: {active} | {len(ex)} of {cov['sparse']['records']} records excluded {why or ''}")
        ans = answer(R["q"], R["hits"])
        st.markdown("#### Answer")
        if not ans["sufficient"]:
            st.warning(ans["note"])
        for i, s in enumerate(ans["sentences"], 1):
            tag = " :red[against / limits the claim]" if s["opposes"] else ""
            st.markdown(f"{i}. {s['text']}{tag}  \n   <small>[{s['title'][:60]} - chars {s['start']}-{s['end']}]</small>", unsafe_allow_html=True)
        st.caption(ans["note"])
        st.markdown("#### Passages")
        for i, h in enumerate(R["hits"][:10], 1):
            with st.expander(f"{i}. {h['title'][:70]} | {h.get('decision_date')} | chars {h['start']}-{h['end']}" + (" | via graph" if h.get("from_graph") else "")):
                st.write(h["text"])
                if h.get("path"):
                    for st_ in h["path"]:
                        st.markdown(f"**edge:** `{st_['edge']}`")
                        st.caption(st_["support"]["text"])
        blocked = [e for e in R["extra"] if e.get("blocked")]
        if blocked:
            st.caption(f"Graph links blocked by the filters: {len(blocked)} (not shown).")

# ================================================================== 3 Reranker
with tabs[2]:
    st.subheader("Fine-tuned reranker (with vs without hard negatives)")
    p = OUT / "search_eval.json"
    if p.exists():
        ev = json.loads(p.read_text(encoding="utf-8"))
        st.write("Public-case averages (passage level):")
        st.json({m: v["passage"] for m, v in ev["averages"].items()})
        if "rerank" in ev:
            st.json(ev["rerank"]["averages"])
        else:
            st.info("Reranking comparison not yet run: needs the dense index and frozen rerankers from Colab, then `python scripts/eval_search.py`.")
    for f in ("train_reranker_log.jsonl", "reranker_selection.json"):
        q = Path("artifacts") / "reranker" / f
        if q.exists():
            st.caption(f)
            st.code(q.read_text(encoding="utf-8")[:4000])
    st.caption("Training data: training_data/relevance_pairs.jsonl (78 hand-checked pairs, 14 questions).")

# ================================================================== 4 Evidence review
with tabs[3]:
    st.subheader("Compare two documents for this client")
    mine = [r for r in ws.documents()]
    opts = [f"{r['document_id']} @ {r['version_id']}" for r in mine]
    if len(opts) >= 2:
        a = st.selectbox("Left", opts, index=0)
        b = st.selectbox("Right", opts, index=min(1, len(opts) - 1))
        if st.button("Compare"):
            la, lb = [tuple(x.strip() for x in o.split("@")) for o in (a, b)]
            st.session_state["cmp"] = compare_documents(ws, la, lb)
        C = st.session_state.get("cmp")
        if C:
            st.write(f"Left: **{C['left_party']}** | Right: **{C['right_party']}**")
            for row in C["rows"]:
                lcol, rcol, vcol = st.columns([3, 3, 2])
                for col, side in ((lcol, row["left"]), (rcol, row["right"])):
                    col.markdown(f"**{row['field']}**: {side['value'] if side and side.get('value') is not None else 'missing'}")
                    if side and side.get("evidence"):
                        col.caption(side["evidence"].get("exact_text", "") if isinstance(side["evidence"], dict) else str(side["evidence"]))
                vcol.markdown((":red[" if row["flag"] else ":green[") + row["comparison"] + "]")
    st.divider()
    st.subheader("Claim checks")
    if matter == "matter-a":
        sc = score_claim_checks(ws)
        c1, c2, c3 = st.columns(3)
        c1.metric("Accuracy", f"{sc['accuracy']:.2f}"); c2.metric("False-acceptance rate", f"{sc['false_acceptance_rate']:.2f}"); c3.write(sc["counts"])
        for r in sc["results"]:
            with st.expander(f"{r['claim_id']}: {r['decision']} (reference {r['reference']}) {'OK' if r['correct'] else 'WRONG'}"):
                st.write(r["claim"]); st.write(r["reason"])
                if r.get("evidence_shown"):
                    st.caption("Evidence: " + r["evidence_shown"])
        st.caption("Rules were written while looking at these nine claims, so this accuracy is optimistic; see README.")
    else:
        st.info("Claim checks for the public sample are for Client A; Client B has no claim set loaded.")

# ================================================================== 5 Meetings
with tabs[4]:
    st.subheader("Meeting roles and minutes")
    mine = ws.meetings()
    if not mine:
        st.info("No meeting transcripts belong to this client.")
    for m in mine:
        row = next((x for x in load_split("public_eval") if m["path"].endswith(x["source_file"].split("/")[-1])), None)
        st.write(f"**{m['document_id']}**")
        if row is None:
            st.warning("No labelled-structure file for this meeting."); continue
        which = st.radio("Model", ["finetuned", "initial"], horizontal=True, key="w" + m["document_id"])
        try:
            clf = OnnxRoleClassifier(which)
            ab = build_inputs(row["spans"])
            out = clf.predict([x for x, _ in ab], [y for _, y in ab])
            spans = [{**s, "role": o["label"], "prob": o["prob"]} for s, o in zip(row["spans"], out)]
            st.markdown(minutes_markdown(build_minutes(spans, row["meeting_date"])))
            st.dataframe([{"speaker": s["speaker"], "text": s["text"][:90], "role": s["role"], "p": round(s["prob"], 2)} for s in spans], hide_index=True)
        except ModelUnavailable as e:
            st.error(str(e))
    ev = OUT / "meeting_eval.json"
    if ev.exists():
        j = json.loads(ev.read_text())
        st.write({k: {"macro_f1": round(v["macro_f1"], 3), "accuracy": round(v["accuracy"], 3)} for k, v in j.items()})
    else:
        st.caption("Initial vs fine-tuned macro-F1 appears here after `python scripts/eval_meeting.py` (needs Colab models).")

# ================================================================== 6 Dependability
with tabs[5]:
    st.subheader("Isolation")
    other = "matter-b" if matter == "matter-a" else "matter-a"
    st.write(f"Working for **{matter}**. Trying to open **{other}**'s private files:")
    for r in [x for x in reg.records if x["matter_id"] == other][:2]:
        try:
            ws.page_text(r["document_id"], r["version_id"], 1)
            st.error("LEAK: opened " + r["document_id"])
        except PermissionError as e:
            st.success(f"refused: {e}")
    st.subheader("Versions and old citations")
    if matter == "matter-a":
        v = reg.versions("matter-a-response", "matter-a")
        st.write([x["version_id"] for x in v])
        cite = ws.cite("matter-a-response", "v1", 0, 0)
        v1_page = ws.page_text("matter-a-response", "v1", 1)[1]["text"]
        i = v1_page.find("28 March 2026")
        old = ws.cite("matter-a-response", "v1", max(0, i - 40), i + 14)
        reg.select_active("matter-a", "matter-a-response", "v2")
        st.write("Old 28-March citation:", ws.resolve_citation(old))
    st.subheader("Performance")
    pj = OUT / "perf.json"
    if pj.exists():
        st.json(json.loads(pj.read_text()))
    st.subheader("Failure drill")
    if st.button("Simulate: open the Hindi page without OCR output"):
        r = extract_page(PACK / "data/raw_pdfs/statute_contract_source_hi.pdf", 2, doc_key="no-such-ocr-key", language="hi")
        ws.log("hindi_page", r["method"] != "failed", r.get("error", ""))
        st.warning(r.get("error")); st.json(ws.events)
