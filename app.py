"""Vaidh - evidence workspace for lawyers and their clients.  Run:  streamlit run app.py"""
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
from vaidh.pipeline import (answer, graph_state, make_engine, petition_question, rerank, search_with_graph)
from vaidh.review import compare_documents, score_claim_checks
from vaidh.workspace import Registry, Workspace

st.set_page_config(page_title="Vaidh", page_icon=":material/balance:", layout="wide")
ui.inject()

CLIENTS = {"matter-a": "Client A", "matter-b": "Client B"}
# Demo accounts for this showcase. They are public on purpose and protect nothing real.
ACCOUNTS = {
    "lawyer@vaidh.demo": {"password": "lawyer-demo", "role": "lawyer", "name": "Demo Lawyer", "matter": "matter-a"},
    "client.a@vaidh.demo": {"password": "client-demo", "role": "client", "name": "Client A", "matter": "matter-a"},
    "client.b@vaidh.demo": {"password": "client-demo", "role": "client", "name": "Client B", "matter": "matter-b"},
}
PAGES = {
    "lawyer": [("Overview", "dashboard"), ("Documents", "description"), ("Research", "search"), ("Review", "fact_check"),
               ("Meetings", "groups"), ("Model quality", "monitoring"), ("Security", "shield")],
    "client": [("Overview", "dashboard"), ("My documents", "description"), ("Meeting notes", "groups"), ("Legal library", "search")],
}


# ------------------------------------------------------------------ sign in
def sign_in(email):
    st.session_state.clear()      # nothing from a previous user survives a sign-in
    st.session_state["user"] = email


def sign_in_screen():
    left, right = st.columns([11, 9], gap="large")
    with left:
        points = "".join(f'<div class="point">{ui.icon(i)} {s}</div>' for i, s in (
            ("manage_search", "Search case law and open the exact passage behind each answer"),
            ("compare", "Compare documents and see where the accounts disagree"),
            ("task_alt", "Turn meeting transcripts into actions and decisions")))
        ui.html('<div class="showcase">' + ui.brand() + '<div class="signin-title">Every fact in your case,<br>traced to its source.</div>'
                '<div class="signin-sub">A workspace where lawyers research and review, and clients follow their own matter.</div>' + points +
                '<div class="preview"><b>Payment status</b> ' + ui.pill("disputed", "red") +
                '<div class="quote">Each side says something different. Open either sentence to see it on the page.</div></div></div>')
    with right:
        with st.container(border=True):
            st.subheader("Sign in")
            role = st.radio("I am a", ["Lawyer", "Client"], horizontal=True)
            with st.form("signin", border=False):
                email = st.text_input("Email", placeholder="lawyer@vaidh.demo" if role == "Lawyer" else "client.a@vaidh.demo")
                password = st.text_input("Password", type="password")
                if st.form_submit_button("Sign in", type="primary", use_container_width=True):
                    acc = ACCOUNTS.get(email.strip().lower())
                    if acc and acc["password"] == password and acc["role"] == role.lower():
                        sign_in(email.strip().lower())
                        st.rerun()
                    st.error("Email, password or role does not match.")
            st.caption("Just looking? Use a demo account.")
            if role == "Lawyer":
                st.button("Continue as demo lawyer", use_container_width=True, on_click=sign_in, args=("lawyer@vaidh.demo",))
            else:
                a, b = st.columns(2)
                a.button("Demo Client A", use_container_width=True, on_click=sign_in, args=("client.a@vaidh.demo",))
                b.button("Demo Client B", use_container_width=True, on_click=sign_in, args=("client.b@vaidh.demo",))


if st.session_state.get("user") not in ACCOUNTS:
    sign_in_screen()
    st.stop()

with st.spinner("Preparing your workspace (first start takes about a minute)..."):
    ensure_models()


# ------------------------------------------------------------------ shared objects
@st.cache_resource(show_spinner="Building the search index...")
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


eng = engine()
reg = registry()
cov = eng.index_coverage()
user = ACCOUNTS[st.session_state["user"]]
role = user["role"]

# ------------------------------------------------------------------ sidebar
st.sidebar.markdown(ui.brand(), unsafe_allow_html=True)
if role == "lawyer":
    matter = st.sidebar.selectbox("Matter", list(CLIENTS), format_func=CLIENTS.get)
else:
    matter = user["matter"]       # a client can never choose another matter
if st.session_state.get("matter") != matter:      # switching matter clears everything that could carry the other client's text
    for k in [k for k in st.session_state if k not in ("user", "matter", "page")]:
        del st.session_state[k]
    st.session_state["matter"] = matter
ws = Workspace(matter, reg)

names = [n for n, _ in PAGES[role]]
if st.session_state.get("page") not in names:
    st.session_state["page"] = names[0]
for name, icon in PAGES[role]:
    st.sidebar.button(name, icon=f":material/{icon}:", key="nav_" + name, use_container_width=True,
                      type="primary" if st.session_state["page"] == name else "tertiary",
                      on_click=lambda n=name: st.session_state.update(page=n))
page = st.session_state["page"]
st.sidebar.markdown(f'<div class="who"><div class="avatar">{ui.initials(user["name"])}</div><div><b>{escape(user["name"])}</b>{escape(st.session_state["user"])}</div></div>', unsafe_allow_html=True)
st.sidebar.button("Sign out", icon=":material/logout:", type="tertiary", on_click=st.session_state.clear)
crumb = f"{CLIENTS[matter]}  /  {page}"


# ------------------------------------------------------------------ data helpers
def matter_documents():
    return [r for r in reg.records if r["matter_id"] == matter]


def meeting_minutes(which="finetuned"):
    """[(meeting, minutes, spans)] for the current matter only."""
    result = []
    for m in ws.meetings():
        row = next((x for x in load_split("public_eval") if m["path"].endswith(x["source_file"].split("/")[-1])), None)
        if row is None:
            continue
        ab = build_inputs(row["spans"])
        out = role_classifier(which).predict([x for x, _ in ab], [y for _, y in ab])
        spans = [{**s, "role": o["label"], "prob": o["prob"]} for s, o in zip(row["spans"], out)]
        result.append((m, build_minutes(spans, row["meeting_date"]), spans))
    return result


def comparison():
    ids = {r["document_id"] for r in matter_documents()}
    if "matter-a-petition" in ids and "matter-a-response" in ids:
        return compare_documents(ws, ("matter-a-petition", "v1"), ("matter-a-response", "v2"))
    return None


def comparison_table(C):
    def cell(side):
        if not side:
            return '<span class="quote">missing</span>'
        evd = side.get("evidence")
        quote = evd.get("exact_text", "") if isinstance(evd, dict) else (evd or "")
        return f'<div class="value">{escape(ui.human(side.get("value")))}</div><div class="quote">{escape(str(quote))}</div>'
    ui.table(["Point", C["left_party"].title(), C["right_party"].title(), "Status"],
             [[f'<b>{escape(ui.human(r["field"]).title())}</b>', cell(r["left"]), cell(r["right"]),
               ui.pill("disputed" if r["flag"] else "consistent", "red" if r["flag"] else "green")] for r in C["rows"]])


def action_cards(mins):
    for x in mins["actions"]:
        who = "?" if x["assignee"] == "not stated" else ui.initials(x["assignee"])
        ui.card(f'<div class="task"><div class="avatar">{escape(who)}</div><div>{escape(x["text"])}<br>' + ui.pill("Owner: " + x["assignee"], "blue")
                + ui.pill("Due: " + x["deadline"]) + ui.pill(x["status"], "green") + "</div></div>")
    if not mins["actions"]:
        st.caption("No actions recorded.")


def decision_cards(mins):
    for x in mins["decisions"]:
        ui.card(escape(x["text"]) + "<br>" + ui.pill(x["status"], "green"), "green")
    if not mins["decisions"]:
        st.caption("No decisions recorded.")


# ------------------------------------------------------------------ pages
def amount_of(side):
    v = side.get("value") if side else None
    if isinstance(v, dict):
        v = v.get("value")
    return v if isinstance(v, (int, float)) else None


def overview():
    C = comparison()
    minutes = meeting_minutes()
    ndocs = len({r["document_id"] for r in matter_documents()})
    tasks = sum(m["summary"]["open_tasks"] for _, m, _ in minutes)
    disputed = sum(bool(r["flag"]) for r in C["rows"]) if C else 0
    ui.banner(f"Welcome, {user['name']}" if role == "client" else f"{CLIENTS[matter]} matter",
              "Here is where your matter stands." if role == "client" else "What needs attention today.",
              [("folder", f"{ndocs} documents"), ("flag", f"{disputed} points in dispute"), ("lock", "Private to this matter")])
    ui.stats([("Documents on file", ndocs, "private to this matter", "description", "blue"),
              ("Points in dispute", disputed, "between the two accounts", "gavel", "red"),
              ("Open actions", tasks, "from meetings", "task_alt", "amber"),
              ("Law library", cov["corpus"]["records"], "public records", "menu_book", "violet")])
    left, right = st.columns(2, gap="medium")
    with left:
        money = []
        for r in (C["rows"] if C else []):
            a, b = amount_of(r["left"]), amount_of(r["right"])
            if a is not None and b is not None:
                money = [(f"{C['left_party'].title()} says received", a, f"INR {a:,.0f}", "#D9505C"),
                         (f"{C['right_party'].title()} says paid", b, f"INR {b:,.0f}", "#3563E9")]
        if money:
            ui.bars("The payment, as each side puts it", money)
        else:
            ui.html('<div class="panel"><div class="h">Payment picture</div><span class="quote">No two accounts to compare for this matter.</span></div>')
    with right:
        dated = [(x["deadline"].removeprefix("by ").strip(), x["text"][:80] + ("..." if len(x["text"]) > 80 else ""))
                 for _, m, _ in minutes for x in m["actions"] if x["deadline"] != "not stated"]
        ui.timeline("Upcoming dates", dated[:4])
    if C:
        st.subheader("Where the accounts differ")
        comparison_table(C)
    if minutes:
        st.subheader("Next actions")
        action_cards({"actions": minutes[0][1]["actions"][:4]})


def documents():
    ui.header(crumb, "Documents", "Open a file, read what it says and check each fact against the page.")
    visible = matter_documents() if role == "client" else [r for r in reg.records if r["matter_id"] in (matter, "shared")]
    labels = {f"{r['document_id']} @ {r['version_id']}": f"{r['path'].split('/')[-1]}  ({'library' if r['matter_id'] == 'shared' else 'your file' if role == 'client' else 'client file'})"
              for r in visible}
    choice = st.selectbox("File", list(labels), format_func=labels.get)
    did, vid = [x.strip() for x in choice.split("@")]
    pno = 31 if did.startswith("statute-contract-extract-source") else (2 if did == "statute-contract-source-hi" else 1)
    rec, pg = ws.page_text(did, vid, pno if pno == 31 else 1)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if pg["method"] == "failed":
            st.error(pg["error"])
        else:
            ui.html(ui.pill("text layer" if pg["method"] == "native" else "scanned (OCR)", "blue"))
            ents = extract_entities(pg["text"], source=f"{did}@{vid}")
            if ents:
                opts = [f"{e['label'].title()}: {e['text']}  [{e['start']}]" for e in ents]
                sel = st.selectbox(f"Key facts ({len(ents)})", opts)
                e = ents[opts.index(sel)]
                sent = next((t for s, en, t in sentences(pg["text"]) if s <= e["start"] < en), pg["text"][max(0, e["start"] - 80):e["end"] + 80])
                ui.card(escape(sent) + '<span class="src">source sentence, highlighted on the page</span>')
                st.session_state["hl"] = sent
            st.text_area("Full text", pg["text"], height=300)
    with c2:
        try:
            st.image(render_page_png(PACK / rec["path"], pno, highlight=st.session_state.get("hl")), caption=f"{rec['path'].split('/')[-1]}, page {pno}")
        except Exception as ex:
            st.warning(f"cannot render page: {ex}")
    if role == "lawyer":
        with st.expander("Upload a file (duplicates and corrected copies are recognised)"):
            up = st.file_uploader("PDF", type=["pdf"])
            if up:
                st.json(reg.classify_upload(up.name, up.getvalue(), matter))


def research():
    ui.header(crumb, "Research" if role == "lawyer" else "Legal library",
              f"{cov['sparse']['records']} public records, {cov['sparse']['words']:,} words. Every sentence links to its source.")
    lawyer = role == "lawyer"
    methods = ["sparse"] + (["dense", "hybrid"] if eng.dense is not None else [])
    mnames = {"sparse": "Keyword", "dense": "Meaning", "hybrid": "Hybrid"}
    pet = ws.page_text("matter-a-petition", "v1", 1)[1]["text"] if lawyer and matter == "matter-a" else None
    start = ""
    if pet and st.toggle("Start from the petition"):
        start = petition_question(pet)
    qtext = st.text_area("Your question", start, height=90, placeholder="e.g. Can agreed damages be recovered without proof of actual loss?")
    method, court, dto, dfrom, dtype, use_graph, use_rr = methods[-1], None, "", "", None, False, "off"
    G = graph_state()
    if lawyer:
        with st.expander("Filters and ranking"):
            f1, f2, f3, f4 = st.columns(4)
            court = f1.selectbox("Court", [None, "Supreme Court of India"], format_func=lambda x: x or "Any")
            dto = f2.text_input("Decided on or before", placeholder="YYYY-MM-DD")
            dfrom = f3.text_input("Decided on or after", placeholder="YYYY-MM-DD")
            dtype = f4.selectbox("Type", [None, "judgment", "statutory_extract"], format_func=lambda x: (x or "Any").replace("_", " "))
            o1, o2, o3 = st.columns(3)
            method = o1.selectbox("Method", methods, index=len(methods) - 1, format_func=mnames.get)
            use_rr = o2.selectbox("Rerank top 20", ["off"] + available_rerankers(), format_func=lambda x: x.replace("_", " "))
            use_graph = o3.checkbox("Follow citation links", disabled=G is None)
    flt = {"court": court, "decision_date_to": dto or None, "decision_date_from": dfrom or None, "document_type": dtype}
    if st.button("Search", type="primary") and qtext.strip():
        t = time.time()
        with st.spinner("Searching..."):
            hits, extra = search_with_graph(eng, qtext, method, flt, 20, use_graph, G[0] if G else None)
            if use_rr != "off":
                hits = rerank(qtext, hits[:20], use_rr)
        st.session_state["res"] = {"q": qtext, "hits": hits, "extra": extra, "ms": (time.time() - t) * 1000, "filters": flt}
    R = st.session_state.get("res")
    if not R:
        return
    ex = eng.excluded_by_filters(R["filters"])
    st.caption(f"{R['ms']:.0f} ms" + (f", {len(ex)} records filtered out ({dict(Counter(ex.values()))})" if ex else ""))
    ans = answer(R["q"], R["hits"])
    st.subheader("Answer")
    if not ans["sufficient"]:
        st.warning(ans["note"])
    for s in ans["sentences"]:
        tag = ui.pill("limits the claim", "red") if s["opposes"] else ""
        ui.card(f'{escape(s["text"])}<br>{tag}<span class="src">{escape(s["title"][:80])}, characters {s["start"]}-{s["end"]}</span>', "red" if s["opposes"] else "")
    st.subheader("Sources")
    for i, h in enumerate(R["hits"][:10], 1):
        with st.expander(f"{i}. {h['title'][:80]}  ({h.get('decision_date') or 'undated'})" + ("  - linked" if h.get("from_graph") else "")):
            st.write(h["text"])
            for step in h.get("path") or []:
                st.markdown(f"**Link:** `{step['edge']}`")
                st.caption(step["support"]["text"])


def review():
    ui.header(crumb, "Review", "Compare two documents and test statements against them.")
    opts = [f"{r['document_id']} @ {r['version_id']}" for r in ws.documents()]
    if len(opts) >= 2:
        c1, c2 = st.columns(2)
        a = c1.selectbox("First document", opts, index=0)
        b = c2.selectbox("Second document", opts, index=min(1, len(opts) - 1))
        if st.button("Compare", type="primary"):
            st.session_state["cmp"] = compare_documents(ws, *[tuple(x.strip() for x in o.split("@")) for o in (a, b)])
        if st.session_state.get("cmp"):
            comparison_table(st.session_state["cmp"])
    else:
        st.info("This matter has fewer than two documents to compare.")
    st.subheader("Statement checks")
    if matter != "matter-a":
        st.info("No statements have been added for this matter.")
        return
    sc = score_claim_checks(ws)
    ui.table(["#", "Statement", "Result", "Why"],
             [[escape(r["claim_id"]), escape(r["claim"]), ui.pill(r["decision"], "green" if r["decision"] == "supported" else "red"),
               f'<span class="quote">{escape(r["reason"])}</span>'] for r in sc["results"]])


def meetings():
    ui.header(crumb, "Meeting notes" if role == "client" else "Meetings", "Actions and decisions drawn from the transcript. Missing details are shown as not stated.")
    which = "finetuned"
    if role == "lawyer" and ws.meetings():
        which = st.radio("Model", ["finetuned", "initial"], horizontal=True, format_func={"finetuned": "Trained", "initial": "Untrained (for comparison)"}.get)
    try:
        found = meeting_minutes(which)
    except ModelUnavailable as e:
        st.error(str(e))
        return
    if not found:
        st.info("There are no meeting transcripts for this matter.")
    for m, mins, spans in found:
        S = mins["summary"]
        ui.stats([("Open actions", S["open_tasks"], "", "task_alt", "blue"), ("Without an owner", S["tasks_without_assignee"], "", "person_off", "amber"),
                  ("Without a date", S["tasks_without_deadline"], "", "event_busy", "red"), ("Proposals not agreed", S["proposals_not_committed"], "", "forum", "violet")])
        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("Actions")
            action_cards(mins)
        with right:
            st.subheader("Decisions")
            decision_cards(mins)
        md = minutes_markdown(mins).replace(" (auto-generated from predicted roles)", "")
        st.download_button("Download minutes", md, file_name="minutes.md", icon=":material/download:", key="d" + m["document_id"])
        if role == "lawyer":
            with st.expander("Label given to each sentence"):
                st.dataframe([{"speaker": s["speaker"], "text": s["text"], "label": s["role"].replace("_", " ").lower(), "confidence": round(s["prob"], 2)} for s in spans],
                             use_container_width=True, hide_index=True)


def quality():
    ui.header(crumb, "Model quality", "Measured on a small fixed test set. Treat the numbers as indicative.")
    ev = read_output("search_eval.json")
    if ev:
        label = {"sparse": "Keyword", "dense": "Meaning", "hybrid": "Hybrid", "with_hard_negatives": "Reranked A", "without_hard_negatives": "Reranked B"}
        rows = [(label[m], v["passage"]["recall"], v["passage"]["mrr"]) for m, v in ev["averages"].items()]
        rows += [(label[k], ev["rerank"]["averages"][k]["recall"], ev["rerank"]["averages"][k]["mrr"])
                 for k in ("with_hard_negatives", "without_hard_negatives") if "rerank" in ev]
        st.subheader("Search accuracy")
        ui.table(["Setup", "Recall@5", "MRR@5"], [[n, f"{r:.2f}", f"{m:.3f}"] for n, r, m in rows])
        st.bar_chart(pd.DataFrame(rows, columns=["Setup", "Recall@5", "MRR@5"]).set_index("Setup"), stack=False, horizontal=True, color=["#2451C7", "#A9BCEF"])
        st.caption("A and B are the reranker trained with and without hard negatives. They differ by one rank on one question, so neither is shown to be better.")
    scores = read_output("meeting_eval.json")
    perf = read_output("perf.json")
    items = []
    if scores:
        items += [("Meeting labels, untrained", f"{scores['initial']['macro_f1']:.2f}", "macro-F1"), ("Meeting labels, trained", f"{scores['finetuned']['macro_f1']:.2f}", "macro-F1")]
    if perf:
        before, after = perf["before_rank_bm25_loop"]["ms_per_query_mean"], perf["after_sparse_matrix"]["ms_per_query_mean"]
        items += [("Keyword search, before", f"{before:.1f} ms", "per query"), ("Keyword search, now", f"{after:.2f} ms", "per query")]
    ui.stats(items)


def security():
    ui.header(crumb, "Security", "Checks that one client's material stays private and old citations stay honest.")
    other = "matter-b" if matter == "matter-a" else "matter-a"
    st.subheader(f"Access to {CLIENTS[other]} files from this matter")
    for r in [x for x in reg.records if x["matter_id"] == other][:2]:
        try:
            ws.page_text(r["document_id"], r["version_id"], 1)
            st.error("Access was NOT blocked for " + r["document_id"])
        except PermissionError as e:
            ui.card(ui.pill("blocked", "green") + " " + escape(str(e)))
    if matter == "matter-a":
        st.subheader("Citation to a corrected document")
        text = ws.page_text("matter-a-response", "v1", 1)[1]["text"]
        i = text.find("28 March 2026")
        old = ws.cite("matter-a-response", "v1", max(0, i - 40), i + 14)
        reg.select_active("matter-a", "matter-a-response", "v2")
        res = ws.resolve_citation(old)
        ui.card(f'"{escape(res["text"].strip())}"<br>' + ui.pill(res["notice"], "blue"))
    st.subheader("Failure handling")
    if st.button("Open a damaged page without its scanned text"):
        r = extract_page(PACK / "data/raw_pdfs/statute_contract_source_hi.pdf", 2, doc_key="no-such-ocr-key", language="hi")
        st.warning(r.get("error"))


{"Overview": overview, "Documents": documents, "My documents": documents, "Research": research, "Legal library": research,
 "Review": review, "Meetings": meetings, "Meeting notes": meetings, "Model quality": quality, "Security": security}[page]()
