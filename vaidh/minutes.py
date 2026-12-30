"""Task 4b: structured, source-linked minutes from PREDICTED span roles (rules downstream of the fine-tuned classifier).

Principles: nothing is invented. Assignee / deadline are filled only when the transcript states them, otherwise 'not stated'.
Suggestions stay 'proposals'; a later decision that rejects / cancels / replaces an earlier item changes that item's status and links to the
later passage. Every item carries the transcript turn, character offsets and the exact quote.
"""
import re

from dateutil import parser as dparser

NEG_COMMIT = re.compile(r"\b(?:will|shall|would|can|could)\s+not\b|\bwon't\b|\bdo not\b|\bnot\s+replace\b", re.I)
FIRST_PERSON = re.compile(r"\b(?:I|I'll|I\s+will|I\s+am\s+going\s+to|I\s+can|I\s+shall)\b")
ACCEPT = re.compile(r"\bI\s+(?:accept|agree\s+to\s+take|will\s+take|confirm)\b", re.I)
CANCEL = re.compile(r"\b(?:cancel(?:led)?|drop(?:ped)?|withdraw(?:n)?|no\s+longer|scrap(?:ped)?|not\s+agreed|have\s+not\s+agreed|not\s+(?:send|proceed|file|go\s+ahead)|will\s+not\s+(?:send|proceed|file)|"
                    r"instead\s+of|replac(?:e|ed|ing)|postpone(?:d)?|defer(?:red)?|keep\s+(?:any\s+)?draft|no\s+one\s+is\s+authori[sz]ed)\b", re.I)
REVISE = re.compile(r"\b(?:revis(?:e|ed)|moved\s+to|extended|brought\s+forward|now\s+due|changed\s+to|rescheduled)\b", re.I)
STOP = set("that this with from have will been were they their there which would should could about after before into than then also".split())


def _words(t):
    return {w for w in re.findall(r"[a-z]{4,}", t.lower()) if w not in STOP}


def _date(text):
    m = re.search(r"\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)(?:\s+\d{4})?", text)
    if not m:
        return None
    try:
        return dparser.parse(m.group(0), dayfirst=True).date().isoformat()
    except Exception:
        return None


def _src(sp):
    return {"turn_id": sp["turn_id"], "speaker": sp["speaker"], "offset_start": sp["offset_start"], "offset_end": sp["offset_end"],
            "quote": sp["text"], "predicted_role": sp["role"], "confidence": round(sp.get("prob", 1.0), 3)}


def _assignee(sp, speakers, prev_actions_same_turn):
    t = sp["text"]
    m = re.match(r"^(" + "|".join(map(re.escape, speakers)) + r")\s*,", t)
    if m:
        return m.group(1), "named in the sentence"
    m = re.search(r"\b(" + "|".join(map(re.escape, speakers)) + r")\s+(?:will|to|should|agrees\s+to|has\s+agreed\s+to)\b", t)
    if m:
        return m.group(1), "named in the sentence"
    if FIRST_PERSON.search(t) and not re.search(r"\bwe\b", t, re.I):
        return sp["speaker"], "first-person commitment by the speaker"
    return None, "no responsible person stated"


def build_minutes(spans, meeting_date=None):
    """spans: ordered dicts with turn_id, speaker, text, offset_start, offset_end, role (+prob)."""
    speakers = sorted({s["speaker"] for s in spans})
    sec = {k: [] for k in ("statements", "legal", "decisions", "documents", "actions", "proposals", "risks", "open_questions", "events")}
    actions = []
    last_action_in_turn = {}
    for i, sp in enumerate(spans):
        r = sp["role"]
        if r in ("FACT",):
            sec["statements"].append({"text": sp["text"], "source": _src(sp)})
        elif r in ("LEGAL_REFERENCE", "LEGAL_INTERPRETATION"):
            sec["legal"].append({"kind": r, "text": sp["text"], "source": _src(sp)})
        elif r == "DECISION":
            sec["decisions"].append({"text": sp["text"], "source": _src(sp), "status": "recorded"})
        elif r == "DOCUMENT_STATUS":
            sec["documents"].append({"text": sp["text"], "source": _src(sp)})
        elif r == "RECOMMENDATION":
            sec["proposals"].append({"text": sp["text"], "source": _src(sp), "status": "proposed - not committed"})
        elif r == "RISK":
            sec["risks"].append({"text": sp["text"], "source": _src(sp)})
        elif r == "OPEN_QUESTION":
            sec["open_questions"].append({"text": sp["text"], "source": _src(sp)})
        elif r == "SCHEDULED_EVENT":
            sec["events"].append({"kind": "scheduled event", "text": sp["text"], "date": _date(sp["text"]), "source": _src(sp)})
        elif r == "ACTION_ITEM":
            if ACCEPT.search(sp["text"]) and actions:
                # an acceptance confirms the most recent action addressed to this speaker; it is not a new task
                tgt = next((a for a in reversed(actions) if a["assignee"] == sp["speaker"]), None)
                if tgt is not None:
                    tgt["accepted_by"] = {"speaker": sp["speaker"], **_src(sp)}
                    tgt["assignee_basis"] = "named in the request and accepted by the same person"
                    continue
            who, basis = _assignee(sp, speakers, None)
            a = {"text": sp["text"], "assignee": who or "not stated", "assignee_basis": basis,
                 "deadline": "not stated", "deadline_iso": None, "status": "open", "source": _src(sp), "history": []}
            if NEG_COMMIT.search(sp["text"]):
                a["type"] = "constraint / negative undertaking"
                a["status"] = "standing constraint"
            else:
                a["type"] = "task"
            actions.append(a)
            last_action_in_turn[sp["turn_id"]] = a
        elif r == "DEADLINE":
            tgt = last_action_in_turn.get(sp["turn_id"])
            d = {"text": sp["text"], "date": _date(sp["text"]), "source": _src(sp)}
            if tgt is not None:
                if tgt["deadline"] != "not stated":
                    tgt["history"].append({"event": "deadline revised", "old": tgt["deadline"], "new": sp["text"], "source": _src(sp)})
                tgt["deadline"], tgt["deadline_iso"], tgt["deadline_source"] = sp["text"].rstrip("."), d["date"], _src(sp)
            else:
                sec["events"].append({"kind": "deadline (not linked to an action in the same turn)", **d})
    # ---- later context: cancellations / revisions of earlier actions, decisions, proposals --------------------------
    for j, sp in enumerate(spans):
        if sp["role"] not in ("DECISION", "ACTION_ITEM", "OTHER", "RECOMMENDATION", "DEADLINE"):
            continue
        t = sp["text"]
        is_cancel = bool(CANCEL.search(t)) and sp["role"] in ("DECISION", "ACTION_ITEM")
        is_revise = bool(REVISE.search(t)) and sp["role"] in ("DECISION", "DEADLINE", "ACTION_ITEM")
        if not (is_cancel or is_revise):
            continue
        w = _words(t)
        for coll, key in ((actions, "action"), (sec["proposals"], "proposal"), (sec["decisions"], "decision")):
            for item in coll:
                if item["source"]["offset_start"] >= sp["offset_start"]:
                    continue
                common = w & _words(item["text"])
                if len(common) >= 2:
                    new = ("cancelled" if is_cancel and not is_revise else "revised") if key != "proposal" else ("not adopted" if is_cancel else "revised")
                    if key == "decision" and is_cancel:
                        new = "superseded"
                    old = item.get("status")
                    item["status"] = new
                    item.setdefault("history", []).append({"event": new, "because": _src(sp), "shared_terms": sorted(common)[:6], "previous_status": old})
    sec["actions"] = actions
    # ---- summary counts + missing fields ---------------------------------------------------------------------
    open_tasks = [a for a in actions if a["type"] == "task" and a["status"] == "open"]
    sec["summary"] = {
        "meeting_date": meeting_date, "participants": speakers, "n_spans": len(spans),
        "open_tasks": len(open_tasks),
        "tasks_without_assignee": sum(a["assignee"] == "not stated" for a in open_tasks),
        "tasks_without_deadline": sum(a["deadline"] == "not stated" for a in open_tasks),
        "proposals_not_committed": sum(p["status"].startswith("proposed") for p in sec["proposals"]),
        "note": "Generated from predicted roles; assignee/deadline shown only when stated in the transcript. Statements are parties' accounts, not verified facts.",
    }
    return sec


def minutes_markdown(m):
    L = ["# Meeting minutes (auto-generated from predicted roles)", ""]
    s = m["summary"]
    L += [f"Date: {s['meeting_date'] or 'not stated'} | Participants: {', '.join(s['participants'])}", ""]
    def sec(title, items, fmt):
        if items:
            L.append(f"## {title}")
            L.extend(fmt(i) for i in items)
            L.append("")
    sec("Decisions", m["decisions"], lambda i: f"- [{i['status']}] {i['text']} ({i['source']['turn_id']})")
    sec("Actions", m["actions"], lambda i: f"- **{i['text']}** - assignee: {i['assignee']}; deadline: {i['deadline']}; status: {i['status']} ({i['source']['turn_id']})")
    sec("Proposals (not commitments)", m["proposals"], lambda i: f"- [{i['status']}] {i['text']} ({i['source']['turn_id']})")
    sec("Documents / evidence status", m["documents"], lambda i: f"- {i['text']} ({i['source']['turn_id']})")
    sec("Risks", m["risks"], lambda i: f"- {i['text']} ({i['source']['turn_id']})")
    sec("Statements reported", m["statements"], lambda i: f"- {i['text']} ({i['source']['turn_id']})")
    sec("Open questions", m["open_questions"], lambda i: f"- {i['text']} ({i['source']['turn_id']})")
    sec("Dates and events", m["events"], lambda i: f"- {i['kind']}: {i['text']} {i.get('date') or ''}")
    return "\n".join(L)
