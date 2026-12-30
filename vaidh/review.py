"""Task 4a: dynamic payment-field comparison and citation (claim) checking.

Nothing here reads data/references/*: those files are only opened by `score_claim_checks` to grade the output.
"""
import re
from collections import Counter

from dateutil import parser as dparser

from .corpus import load_documents, read_jsonl
from .extract import extract_entities, sentences
from .paths import DATA
from .workspace import SHARED, Workspace

PARTIAL = re.compile(r"\breceived\s+only\b|\bpartial(?:ly)?\b|\bpart[- ]payment\b|\bonly\s+(?:INR|Rs)", re.I)
FULL = re.compile(r"\bcompleted\s+in\s+full\b|\bpaid\s+in\s+full\b|\bfully\s+paid\b|\bpayment\s+was\s+completed\b", re.I)
PAYVERB = re.compile(r"\b(?:received|paid)\b", re.I)         # 'unpaid' does not match \bpaid\b
DATE_MISSING = re.compile(r"\b(?:does|do)\s+not\s+(?:state|record|give|specify|mention)\b.{0,60}\bdate\b|\bdate\b.{0,60}\bnot\s+(?:stated|recorded|given)\b", re.I | re.S)


def parse_amount(s):
    digits = re.sub(r"[^\d.]", "", s.replace(",", ""))
    return float(digits) if "." in digits else int(digits)


def to_iso(s):
    return dparser.parse(s, dayfirst=True).date().isoformat()


def party_role(title, text=""):
    t = (title or "").upper()
    if "PETITION" in t:
        return "petitioner"
    if "RESPONSE" in t or "REPLY" in t:
        return "respondent"
    return "party"


def extract_payment_fields(text, title, ref):
    """ref = dict(document_id, version_id, page, source_file) copied into each evidence object."""
    sents = sentences(text)
    ev = lambda s: {**ref, "offset_start": s[0], "offset_end": s[1], "exact_text": s[2], "offset_representation": "native_pdf_page_text"}
    who = party_role(title)
    out = {"party": who, "fields": {}}

    status = None
    for s in sents:
        if PARTIAL.search(s[2]):
            status = ("partial_payment_asserted", s); break
        if FULL.search(s[2]):
            status = ("full_payment_asserted", s); break
    out["fields"]["payment_status"] = ({"value": status[0], "evidence": ev(status[1])} if status
                                       else {"value": None, "status": "missing", "evidence": None})

    pay = None
    for s in sents:
        if PAYVERB.search(s[2]) and not DATE_MISSING.search(s[2]):
            am = [e for e in extract_entities(s[2]) if e["label"] == "AMOUNT"]
            if am:
                pay = (s, am[0]); break
    if pay:
        s, am = pay
        out["fields"]["amount_paid"] = {"value": parse_amount(am["text"]), "currency": "INR", "evidence": ev(s)}
        dates = [e for e in extract_entities(s[2]) if e["label"] == "DATE"]
        if dates:                      # the date must sit in the payment sentence itself; never borrowed from elsewhere
            out["fields"]["payment_date"] = {"value": to_iso(dates[0]["text"]), "evidence": ev(s)}
        else:
            miss = next((x for x in sents if DATE_MISSING.search(x[2])), None)
            out["fields"]["payment_date"] = {"value": None, "status": "missing", "evidence": ev(miss) if miss else None,
                                             "note": "no date in the payment sentence" + (" and the document says so" if miss else "")}
    else:
        out["fields"]["amount_paid"] = {"value": None, "status": "missing", "evidence": None}
        out["fields"]["payment_date"] = {"value": None, "status": "missing", "evidence": None}
    return out


def compare_fields(a, b):
    rows = []
    for f in ("payment_status", "amount_paid", "payment_date"):
        va, vb = a["fields"][f], b["fields"][f]
        x, y = va.get("value"), vb.get("value")
        if x is None and y is None:
            verdict = "both_missing"
        elif x is None or y is None:
            verdict = "one_missing_one_asserted"
        elif x == y:
            verdict = "agree"
        else:
            verdict = "conflicting_assertions_no_court_finding"
        rows.append({"field": f, "left": va, "right": vb, "comparison": verdict, "flag": verdict not in ("agree",)})
    return rows


def compare_documents(ws: Workspace, left, right):
    """left/right = (document_id, version_id). Reads the selected documents' text; returns the side-by-side table."""
    res = []
    for did, vid in (left, right):
        rec, page = ws.page_text(did, vid, 1)
        if page["method"] == "failed":
            raise RuntimeError(page["error"])
        ref = {"document_id": did, "version_id": vid, "page": 1, "source_file": rec["path"]}
        res.append(extract_payment_fields(page["text"], rec["title"], ref))
    return {"left_party": res[0]["party"], "right_party": res[1]["party"], "rows": compare_fields(*res)}


# ====================================================================================== claim checker
COURT_FINDING = re.compile(r"\b(?:court|judge|tribunal|bench)\b.{0,40}\b(?:found|held|decided|ruled|established|determined)\b"
                           r"|\bestablish(?:es|ed)?\b|\bproves?\b|\bproved\b|\bconfirm(?:s|ed)\b|\bit\s+is\s+established\b", re.I)
PARTY_CUE = re.compile(r"\b(?:says|said|states|stated|asserts?|alleges?|claims?|contends?)\b", re.I)
COURT_IN_EVIDENCE = re.compile(r"\b(?:court|bench)\b.{0,40}\b(?:found|held|decided|ruled)\b|\bwe\s+(?:hold|find)\b", re.I)
AGREE_CLAIM = re.compile(r"\b(?:parties\s+agree|both\s+(?:parties|sides)|undisputed|common\s+ground|admit(?:s|ted)?)\b", re.I)
CONFLICT_CUE = re.compile(r"\b(?:disputes?|denies|denied|contests?|conflicting|contradict\w*)\b", re.I)
SPEAKER = {"petitioner": re.compile(r"\bpetition(?:er)?\b", re.I), "respondent": re.compile(r"\b(?:respondent|reply|response)\b", re.I)}


def _ents(text):
    es = extract_entities(text)
    amounts = {parse_amount(e["text"]) for e in es if e["label"] == "AMOUNT"}
    dates = set()
    for e in es:
        if e["label"] == "DATE":
            try:
                dates.add(to_iso(e["text"]))
            except Exception:
                pass
    orgs = {e["text"].lower() for e in es if e["label"] == "ORG"}
    return amounts, dates, orgs


def check_claim(claim, evidence_text, evidence_doc_title="", evidence_is_public_judgment=False):
    """Deterministic checker. Returns (decision, reason, signals). Uses only the claim + permitted evidence text."""
    c_am, c_dt, c_org = _ents(claim)
    e_am, e_dt, e_org = _ents(evidence_text)
    sig = {"claim_amounts": sorted(c_am), "claim_dates": sorted(c_dt), "evidence_amounts": sorted(e_am), "evidence_dates": sorted(e_dt)}

    if c_dt and DATE_MISSING.search(evidence_text) and not (c_dt & e_dt):
        return "unsupported", "The cited passage says the date is not stated; it cannot establish " + ", ".join(sorted(c_dt)) + ".", sig
    if COURT_FINDING.search(claim) and not COURT_IN_EVIDENCE.search(evidence_text):
        return "unsupported", ("The claim attributes a finding/establishment to a court or document, but the passage only records a "
                               "party's assertion (no court finding)." if PARTY_CUE.search(evidence_text) else
                               "The claim attributes a finding, but the passage records no court finding."), sig
    if c_dt and not c_dt <= e_dt:
        if e_dt:
            return "unsupported", f"The claim date(s) {sorted(c_dt)} do not match the date(s) in the cited text {sorted(e_dt)}.", sig
        return "unsupported", f"The date(s) {sorted(c_dt)} do not appear in the cited passage.", sig
    if c_am and not c_am <= e_am:
        return "unsupported", f"Amount(s) {sorted(c_am)} do not appear in the cited passage" + (f" (it contains {sorted(e_am)})." if e_am else "."), sig
    if AGREE_CLAIM.search(claim) and CONFLICT_CUE.search(evidence_text):
        return "unsupported", "The claim says the parties agree, but the passage records a dispute / denial (conflicting accounts).", sig
    if c_org and not c_org <= e_org and evidence_is_public_judgment:
        return "unsupported", "Parties named in the claim do not appear in the public authority; it cannot establish a private payment.", sig
    for who, rx in SPEAKER.items():
        if rx.search(claim) and not SPEAKER[who].search(evidence_doc_title or "") and (evidence_doc_title or "").strip():
            others = [k for k in SPEAKER if k != who and SPEAKER[k].search(evidence_doc_title)]
            if others:
                return "unsupported", f"The claim speaks of the {who}, but the cited document is the {others[0]}'s.", sig
    if re.search(r"\bonly\b", claim, re.I) and not re.search(r"\bonly\b", evidence_text, re.I):
        return "needs_review", "The claim says 'only' but the passage does not; qualifier cannot be confirmed automatically.", sig
    if c_am or c_dt:
        kind = "party assertion" if PARTY_CUE.search(evidence_text) else "statement in the passage"
        return "supported", f"All amounts/dates in the claim appear in the cited passage ({kind}); this shows what was said, not that a payment occurred.", sig
    # no checkable entity: fall back to lexical coverage
    toks = {t for t in re.findall(r"[a-z]{4,}", claim.lower())}
    cov = len(toks & set(re.findall(r"[a-z]{4,}", evidence_text.lower()))) / max(1, len(toks))
    sig["lexical_coverage"] = round(cov, 2)
    if cov >= 0.85:
        return "supported", f"Claim wording is covered by the passage (coverage {cov:.2f}); no amounts/dates to verify.", sig
    return "needs_review", f"No amount or date to verify and only {cov:.2f} lexical coverage; a person should decide.", sig


def run_claim(ws: Workspace, case):
    """Checks one claim for `ws.matter_id`. Private evidence of another matter is refused *before* any text is read."""
    ce = case["cited_evidence"]
    claim = case["claim"]
    base = {"claim_id": case.get("claim_id"), "claim": claim, "matter_id": ws.matter_id,
            "cited": {k: ce.get(k) for k in ("document_id", "version_id", "page", "offset_start", "offset_end")}}
    corpus = load_documents()
    if ce["document_id"] in corpus:                       # public judgment / statute -> shared
        d = corpus[ce["document_id"]]
        text = d["text"][ce["offset_start"]:ce["offset_end"]]
        title, public = d.get("title", ""), d.get("document_type") == "judgment"
        source = {"public_document": ce["document_id"], "title": d.get("title")}
    else:
        rec = next((r for r in ws.reg.records if r["document_id"] == ce["document_id"] and r["version_id"] == ce.get("version_id")), None)
        if rec is None:
            return {**base, "decision": "needs_review", "reason": "Cited document is unknown to the registry.", "evidence_shown": None}
        try:
            ws.reg.check_access(rec["matter_id"], ws.matter_id, "cited evidence")
        except PermissionError:
            ws.log("claim_check", False, f"denied cross-matter evidence for {base['claim_id']}")
            return {**base, "decision": "unsupported", "evidence_shown": None, "reason":
                    "The cited source belongs to another client's matter. It was not opened and its text is withheld; "
                    "nothing in this matter's documents supports the claim."}
        rec, page = ws.page_text(ce["document_id"], ce["version_id"], ce.get("page", 1))
        text = page["text"][ce["offset_start"]:ce["offset_end"]]
        title, public = rec["title"], False
        source = {"file": rec["path"], "version": rec["version_id"]}
    decision, reason, sig = check_claim(claim, text, title, public)
    return {**base, "decision": decision, "reason": reason, "signals": sig, "evidence_shown": text, "source": source}


REF_MAP = {"supported_as_party_assertion": "supported"}   # every other reference_status maps to 'unsupported'


def score_claim_checks(ws: Workspace):
    """Run C01..C09 through the checker, then (only afterwards) compare with reference_status."""
    cases = read_jsonl(DATA / "references" / "claim_checks.jsonl")
    results = []
    for c in cases:
        blind = {k: v for k, v in c.items() if k not in ("reference_status", "reference_basis", "counterfactual_of")}
        r = run_claim(ws, blind)
        ref = REF_MAP.get(c["reference_status"], "unsupported")
        r.update({"reference": ref, "reference_status": c["reference_status"], "correct": r["decision"] == ref})
        results.append(r)
    n = len(results)
    cnt = Counter(r["decision"] for r in results)
    acc = sum(r["correct"] for r in results) / n
    ref_uns = [r for r in results if r["reference"] == "unsupported"]
    far = sum(r["decision"] == "supported" for r in ref_uns) / max(1, len(ref_uns))
    return {"n": n, "accuracy": acc, "false_acceptance_rate": far, "counts": dict(cnt), "results": results,
            "needs_review_counted_incorrect": True}
