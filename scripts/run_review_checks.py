"""Task 4a + Task 5 checks: payment comparison (dynamic), C01-C09, revision/citation, client isolation. Writes outputs/review_checks.json."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh.paths import OUT, DATA
from vaidh.review import compare_documents, score_claim_checks
from vaidh.workspace import Registry, Workspace

reg = Registry()
A = Workspace("matter-a", reg)
out = {}

cmp_v1 = compare_documents(A, ("matter-a-petition", "v1"), ("matter-a-response", "v1"))
out["comparison_petition_vs_v1"] = cmp_v1
reg.select_active("matter-a", "matter-a-response", "v2")
cmp_v2 = compare_documents(A, ("matter-a-petition", "v1"), ("matter-a-response", "v2"))
out["comparison_petition_vs_v2"] = cmp_v2
for name, c in (("v1", cmp_v1), ("v2", cmp_v2)):
    print("== petition vs response", name)
    for r in c["rows"]:
        print(f"  {r['field']:15} petition={r['left'].get('value')!s:26} response={r['right'].get('value')!s:26} -> {r['comparison']}")

old = {"document_id": "matter-a-response", "version_id": "v1", "page": 1, "offset_start": 307, "offset_end": 360}
res = A.resolve_citation(old)
print("old citation:", repr(res["text"]), "|", res.get("notice"))
out["old_citation_after_correction"] = res

sc = score_claim_checks(A)
print("claim checks: acc %.3f  FAR %.3f  counts %s" % (sc["accuracy"], sc["false_acceptance_rate"], sc["counts"]))
for r in sc["results"]:
    print(" ", r["claim_id"], r["decision"], "(ref %s)" % r["reference"], "OK" if r["correct"] else "WRONG", "-", r["reason"][:100])
out["claim_checks"] = sc

# isolation
B = Workspace("matter-b", reg)
try:
    B.page_text("matter-a-petition", "v1", 1); print("LEAK")
except PermissionError as e:
    print("B -> A doc blocked:", e)
try:
    B.meeting_text("client_a_meeting"); print("LEAK meeting")
except (PermissionError, KeyError) as e:
    print("B -> A meeting blocked:", type(e).__name__, e)
print("A meetings:", [m["document_id"] for m in A.meetings()], "| B meetings:", [m["document_id"] for m in B.meetings()])
(OUT / "review_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
