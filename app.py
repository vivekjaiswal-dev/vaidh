"""Vaidh - local evidence workspace for lawyers.  Run:  streamlit run app.py   (no login, no paid API, no GPU)."""
import json
import time
from collections import Counter
from html import escape

import pandas as pd
import streamlit as st

from vaidh import ui
from vaidh.extract import extract_entities, extract_page, render_page_png, sentences
from vaidh.fetch_models import ensure_models
from vaidh.meeting_data import build_inputs, load_split
from vaidh.minutes import build_minutes, minutes_markdown
from vaidh.onnx_models import ModelUnavailable, OnnxRoleClassifier, available_rerankers
from vaidh.paths import OUT, PACK
from vaidh.pipeline import (answer, graph_state, load_queries, make_engine, petition_question, rerank, search_with_graph)
from vaidh.review import compare_documents, score_claim_checks
from vaidh.workspace import Registry, Workspace

st.set_page_config(page_title="Vaidh - evidence workspace", page_icon="⚖️", layout="wide")
ui.inject()

with st.spinner("First start: downloading models (about a minute)..."):
    ensure_models()


@st.cache_resource(show_spinner="Building indexes (first run only)...")
def engine():
    return make_engine()


@st.cache_resource
def registry():
    return Registry()


@st.cache_resource(max_entries=1)
def role_classifier(which):
    return OnnxRoleClassifier(which)


def read_output(name):
    p = OUT / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


CLIENTS = {"matter-a": "Client A", "matter-b": "Client B"}
eng = engine()
reg = registry()
queries, refs = load_queries()
cov = eng.index_coverage()

# ------------------------------------------------------------------ sidebar: client switch
st.sidebar.title("⚖️ Vaidh")
matter = st.sidebar.selectbox("Working for", list(CLIENTS), format_func=CLIENTS.get)
if st.session_state.get("matter") != matter:      # switching client clears everything that could carry the other client's text
    for k in [k for k in st.session_state if k not in ("matter",)]:
        del st.session_state[k]
    st.session_state["matter"] = matter
ws = Workspace(matter, reg)
st.sidebar.markdown(f"Private files of **{CLIENTS[matter]}** and the shared public law library are visible. Nothing else.")
st.sidebar.divider()
st.sidebar.markdown("**System status**")
st.sidebar.markdown(("🟢" if eng.dense is not None else "🟠") + " Meaning-based (dense) search")
st.sidebar.markdown(("🟢" if available_rerankers() else "🟠") + " Fine-tuned reranker")
st.sidebar.markdown(("🟢" if graph_state() else "🟠") + " Knowledge graph")
st.sidebar.divider()
st.sidebar.caption("Sample data is synthetic or public. This is not legal advice.")

ui.hero("Vaidh", "An evidence workspace for lawyers: search the law, check claims and write meeting minutes, with every result linked to its source.",
        [(f"{cov['sparse']['records']} / {cov['corpus']['records']}", "public records indexed"),
         (f"{cov['sparse']['words']:,}", "words searchable"),
         (f"{cov['sparse']['passages']:,}", "passages"),
         (CLIENTS[matter], "active workspace")])

tabs = st.tabs(["📄 Documents", "🔎 Research", "🎯 Reranker", "🧾 Evidence", "🗣️ Meetings", "🛡️ Safeguards"])

# ================================================================== 1 Documents
with tabs[0]:
    st.subheader("Read a file, find the facts, check the source")
    visible = [r for r in reg.records if r["matter_id"] in (matter, "shared")]
    choice = st.selectbox("Open a file", [f"{r['document_id']} @ {r['version_id']}" for r in visible])
    did, vid = [x.strip() for x in choice.split("@")]
    pno = 31 if did.startswith("statute-contract-extract-source") else (2 if did == "statute-contract-source-hi" else 1)
    rec, page = ws.page_text(did, vid, pno if pno == 31 else 1)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        how = ui.pill(f"read by: {page['method']}", "blue") + ui.pill(page["quality"]["reason"], "gold")
        if page.get("switched_because"):
            how += ui.pill("switched: " + str(page["switched_because"]), "red")
        ui.html(how)
        if page["method"] == "failed":
            st.error(page["error"])
        else:
            ents = extract_entities(page["text"], source=f"{did}@{vid}")
            if ents:
                labels = [f"{e['label']}: {e['text']}  [{e['start']}:{e['end']}]" for e in ents]
                sel = st.selectbox(f"Facts found ({len(ents)}) - pick one to see where it comes from", labels)
                e = ents[labels.index(sel)]
                sent = next((t for s, en, t in sentences(page["text"]) if s <= e["start"] < en), page["text"][max(0, e["start"] - 80):e["end"] + 80])
                ui.card(f'<div class="label">Source sentence</div>{escape(sent)}', "gold")
                st.session_state["hl"] = sent
            st.text_area("Extracted text", page["text"], height=260)
    with c2:
        try:
            st.image(render_page_png(PACK / rec["path"], pno, highlight=st.session_state.get("hl")), caption=f"{rec['path'].split('/')[-1]}, page {pno}")
        except Exception as ex:
            st.warning(f"cannot render page: {ex}")
    with st.expander("All files in this workspace"):
        st.dataframe([{"file": r["path"].split("/")[-1], "document": r["document_id"], "version": r["version_id"],
                       "scope": "shared" if r["matter_id"] == "shared" else CLIENTS[r["matter_id"]], "language": r["language"], "sha256": r["sha256"][:12]}
                      for r in visible], use_container_width=True, hide_index=True)
    with st.expander("Upload a file - duplicates and corrected copies are recognised"):
        up = st.file_uploader("PDF", type=["pdf"])
        if up:
            st.json(reg.classify_upload(up.name, up.getvalue(), matter))

# ================================================================== 2 Research
with tabs[1]:
    st.subheader("Ask the law library")
    methods = ["sparse"] + (["dense", "hybrid"] if eng.dense is not None else [])
    names = {"sparse": "Keyword (BM25)", "dense": "Meaning (dense)", "hybrid": "Hybrid"}
    pet = ws.page_text("matter-a-petition", "v1", 1)[1]["text"] if matter == "matter-a" else None
    c1, c2 = st.columns([3, 1])
    mode = c1.radio("Question from", ["Type a question"] + (["Derive from the Client A petition"] if pet else []), horizontal=True)
    method = c2.selectbox("Search method", methods, index=len(methods) - 1, format_func=names.get)
    qtext = st.text_area("Question", petition_question(pet) if mode.startswith("Derive") else "", height=90,
                         placeholder="e.g. Can agreed damages be recovered without proof of actual loss?")
    with st.expander("Filters and options"):
        f1, f2, f3, f4 = st.columns(4)
        court = f1.selectbox("Court", [None, "Supreme Court of India"], format_func=lambda x: x or "(any)")
        dto = f2.text_input("Decided on or before", "", placeholder="YYYY-MM-DD")
        dfrom = f3.text_input("Decided on or after", "", placeholder="YYYY-MM-DD")
        dtype = f4.selectbox("Type", [None, "judgment", "statutory_extract"], format_func=lambda x: (x or "(any)").replace("_", " "))
        o1, o2 = st.columns(2)
        G = graph_state()
        use_graph = o1.checkbox("Use the knowledge graph", value=False, disabled=G is None)
        use_rr = o2.selectbox("Rerank the top 20", ["off"] + available_rerankers(), format_func=lambda x: x.replace("_", " "))
    flt = {"court": court, "decision_date_to": dto or None, "decision_date_from": dfrom or None, "document_type": dtype}
    if st.button("Search", type="primary") and qtext.strip():
        t = time.time()
        with st.spinner("Searching..."):
            hits, extra = search_with_graph(eng, qtext, method, flt, 20, use_graph, G[0] if G else None)
            if use_rr != "off":
                hits = rerank(qtext, hits[:20], use_rr)
        st.session_state["res"] = {"q": qtext, "hits": hits, "extra": extra, "ms": (time.time() - t) * 1000, "filters": flt}
    R = st.session_state.get("res")
    if R:
        ex = eng.excluded_by_filters(R["filters"])
        active = {k: v for k, v in R["filters"].items() if v}
        st.caption(f"{R['ms']:.0f} ms · filters: {', '.join(active.values()) if active else 'none'} · {len(ex)} records excluded {dict(Counter(ex.values())) if ex else ''}")
        ans = answer(R["q"], R["hits"])
        st.markdown("#### Answer")
        if not ans["sufficient"]:
            st.warning(ans["note"])
        for i, s in enumerate(ans["sentences"], 1):
            tag = ui.pill("against / limits the claim", "red") if s["opposes"] else ""
            ui.card(f'<b>{i}.</b> {escape(s["text"])}{tag}<br><span class="src">{escape(s["title"][:70])} · characters {s["start"]}-{s["end"]}</span>',
                    "red" if s["opposes"] else "gold")
        st.caption(ans["note"])
        st.markdown("#### Supporting passages")
        for i, h in enumerate(R["hits"][:10], 1):
            with st.expander(f"{i}. {h['title'][:70]}  ·  {h.get('decision_date') or 'no date'}" + ("  ·  via graph" if h.get("from_graph") else "")):
                st.write(h["text"])
                st.caption(f"characters {h['start']}-{h['end']}")
                for step in h.get("path") or []:
                    st.markdown(f"**link:** `{step['edge']}`")
                    st.caption(step["support"]["text"])
        blocked = [e for e in R["extra"] if e.get("blocked")]
        if blocked:
            st.caption(f"Graph links blocked by the filters: {len(blocked)} (not shown).")

# ================================================================== 3 Reranker
with tabs[2]:
    st.subheader("Does reranking help?")
    ev = read_output("search_eval.json")
    if not ev:
        st.info("Run `python scripts/eval_search.py` to create the comparison.")
    else:
        rows = [{"setup": names[m], "Recall@5": v["passage"]["recall"], "MRR@5": v["passage"]["mrr"]} for m, v in ev["averages"].items()]
        for key, label in (("with_hard_negatives", "Reranked A"), ("without_hard_negatives", "Reranked B")):
            if "rerank" in ev and key in ev["rerank"]["averages"]:
                rows.append({"setup": label, **{"Recall@5": ev["rerank"]["averages"][key]["recall"], "MRR@5": ev["rerank"]["averages"][key]["mrr"]}})
        df = pd.DataFrame(rows)
        st.dataframe(df.style.format({"Recall@5": "{:.2f}", "MRR@5": "{:.3f}"}), use_container_width=True, hide_index=True)
        st.caption("Reranked A = Hybrid + reranker trained with hard negatives. Reranked B = without them.")
        st.bar_chart(df.set_index("setup")[["Recall@5", "MRR@5"]], stack=False, horizontal=True, color=["#24365C", "#C9A45C"])
    ui.card("<b>How to read this.</b> Scores are passage level on 10 public questions. Validation was saturated and the two rerankers differ by one rank on one question, "
            "so this does not show that hard negatives help. Training set: 78 hand-checked pairs over 14 questions.", "gold")

# ================================================================== 4 Evidence review
with tabs[3]:
    st.subheader("Compare two documents")
    opts = [f"{r['document_id']} @ {r['version_id']}" for r in ws.documents()]
    if len(opts) >= 2:
        c1, c2 = st.columns(2)
        a = c1.selectbox("Left", opts, index=0)
        b = c2.selectbox("Right", opts, index=min(1, len(opts) - 1))
        if st.button("Compare", type="primary"):
            la, lb = [tuple(x.strip() for x in o.split("@")) for o in (a, b)]
            st.session_state["cmp"] = compare_documents(ws, la, lb)
        C = st.session_state.get("cmp")
        if C:
            def cell(side):
                if not side:
                    return '<span class="quote">missing</span>'
                evd = side.get("evidence")
                quote = evd.get("exact_text", "") if isinstance(evd, dict) else (evd or "")
                return f'<div class="value">{escape(ui.human(side.get("value")))}</div><div class="quote">{escape(str(quote))}</div>'
            body = "".join(f'<tr><td><b>{escape(ui.human(r["field"]))}</b></td><td>{cell(r["left"])}</td><td>{cell(r["right"])}</td>'
                           f'<td>{ui.pill(ui.human(r["comparison"]), "red" if r["flag"] else "green")}</td></tr>' for r in C["rows"])
            ui.html(f'<table class="cmp"><tr><th>Field</th><th>{escape(C["left_party"].title())}</th><th>{escape(C["right_party"].title())}</th><th>Result</th></tr>{body}</table>')
    else:
        st.info("This client has fewer than two documents to compare.")
    st.subheader("Claim checks")
    if matter == "matter-a":
        sc = score_claim_checks(ws)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{sc['accuracy']:.2f}")
        c2.metric("False-acceptance rate", f"{sc['false_acceptance_rate']:.2f}")
        c3.metric("Supported", sc["counts"].get("supported", 0))
        c4.metric("Unsupported", sc["counts"].get("unsupported", 0))
        for r in sc["results"]:
            icon = "✅" if r["decision"] == "supported" else "❌"
            with st.expander(f"{icon} {r['claim_id']} · {r['decision']} · {r['claim']}"):
                st.write(r["reason"])
                if r.get("evidence_shown"):
                    ui.card(f'<div class="label">Evidence</div>{escape(str(r["evidence_shown"]))}', "green" if r["decision"] == "supported" else "red")
        st.caption("The rules were written while looking at these nine claims, so this accuracy is optimistic.")
    else:
        st.info("The sample claim set belongs to Client A only.")

# ================================================================== 5 Meetings
with tabs[4]:
    st.subheader("From transcript to minutes")
    mine = ws.meetings()
    if not mine:
        st.info("No meeting transcripts belong to this client.")
    for m in mine:
        row = next((x for x in load_split("public_eval") if m["path"].endswith(x["source_file"].split("/")[-1])), None)
        if row is None:
            st.warning("No labelled-structure file for this meeting.")
            continue
        which = st.radio("Model", ["finetuned", "initial"], horizontal=True, key="w" + m["document_id"],
                         format_func={"finetuned": "Fine-tuned", "initial": "Before training"}.get)
        try:
            clf = role_classifier(which)
            ab = build_inputs(row["spans"])
            out = clf.predict([x for x, _ in ab], [y for _, y in ab])
            spans = [{**s, "role": o["label"], "prob": o["prob"]} for s, o in zip(row["spans"], out)]
            mins = build_minutes(spans, row["meeting_date"])
            S = mins["summary"]
            k = st.columns(4)
            k[0].metric("Open tasks", S["open_tasks"])
            k[1].metric("Without assignee", S["tasks_without_assignee"])
            k[2].metric("Without deadline", S["tasks_without_deadline"])
            k[3].metric("Proposals not committed", S["proposals_not_committed"])
            left, right = st.columns(2, gap="large")
            with left:
                st.markdown("#### Action items")
                for x in mins["actions"]:
                    ui.card(f'{escape(x["text"])}<br>' + ui.pill("who: " + x["assignee"], "blue") + ui.pill("by: " + x["deadline"], "gold")
                            + ui.pill(x["status"], "green") + f'<span class="src">{escape(x["source"]["turn_id"])}</span>')
                if not mins["actions"]:
                    st.caption("None found.")
            with right:
                st.markdown("#### Decisions")
                for x in mins["decisions"]:
                    ui.card(f'{escape(x["text"])}<br>' + ui.pill(x["status"], "green") + f'<span class="src">{escape(x["source"]["turn_id"])}</span>', "green")
                if not mins["decisions"]:
                    st.caption("None found.")
            md = minutes_markdown(mins)
            with st.expander("Full minutes"):
                st.markdown(md)
            st.download_button("Download minutes", md, file_name="minutes.md", key="d" + m["document_id"])
            with st.expander("Role predicted for every sentence"):
                st.dataframe([{"speaker": s["speaker"], "text": s["text"], "role": s["role"].replace("_", " "), "confidence": round(s["prob"], 2)} for s in spans],
                             use_container_width=True, hide_index=True)
        except ModelUnavailable as e:
            st.error(str(e))
    scores = read_output("meeting_eval.json")
    if scores:
        st.markdown("#### Effect of fine-tuning (337 held-out sentences)")
        k = st.columns(2)
        k[0].metric("Macro-F1 before training", f"{scores['initial']['macro_f1']:.3f}")
        k[1].metric("Macro-F1 fine-tuned", f"{scores['finetuned']['macro_f1']:.3f}", f"+{scores['finetuned']['macro_f1'] - scores['initial']['macro_f1']:.3f}")

# ================================================================== 6 Safeguards
with tabs[5]:
    st.subheader("Client isolation")
    other = "matter-b" if matter == "matter-a" else "matter-a"
    st.write(f"You are working for {CLIENTS[matter]}. This test tries to open {CLIENTS[other]}'s private files.")
    for r in [x for x in reg.records if x["matter_id"] == other][:2]:
        try:
            ws.page_text(r["document_id"], r["version_id"], 1)
            st.error("LEAK: opened " + r["document_id"])
        except PermissionError as e:
            ui.card(ui.pill("refused", "green") + f" {escape(str(e))}", "green")
    st.subheader("Corrected documents and old citations")
    if matter == "matter-a":
        v1_page = ws.page_text("matter-a-response", "v1", 1)[1]["text"]
        i = v1_page.find("28 March 2026")
        old = ws.cite("matter-a-response", "v1", max(0, i - 40), i + 14)
        reg.select_active("matter-a", "matter-a-response", "v2")
        res = ws.resolve_citation(old)
        ui.card(f'<div class="label">Old citation still opens {escape(res["opened_version"])}</div>“{escape(res["text"].strip())}”<br>'
                + ui.pill(res["notice"], "gold"), "gold")
    else:
        st.caption("Client B has no corrected document.")
    st.subheader("Speed")
    pj = read_output("perf.json")
    if pj:
        before, after = pj["before_rank_bm25_loop"], pj["after_sparse_matrix"]
        k = st.columns(3)
        k[0].metric("Keyword search before", f"{before['ms_per_query_mean']:.1f} ms")
        k[1].metric("After precomputed matrix", f"{after['ms_per_query_mean']:.2f} ms")
        k[2].metric("Speed-up", f"{before['ms_per_query_mean'] / after['ms_per_query_mean']:.0f}x")
        with st.expander("Full measurement"):
            st.json(pj)
    st.subheader("Failure drill")
    if st.button("Simulate: open the Hindi page without OCR output"):
        r = extract_page(PACK / "data/raw_pdfs/statute_contract_source_hi.pdf", 2, doc_key="no-such-ocr-key", language="hi")
        ws.log("hindi_page", r["method"] != "failed", r.get("error", ""))
        st.warning(r.get("error"))
        st.json(ws.events)

ui.html('<div class="foot">Vaidh · built with Streamlit and ONNX Runtime · runs on CPU, no paid API</div>')
