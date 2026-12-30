"""Sanity test of vaidh.minutes using GOLD labels as an oracle (isolates the downstream rules from classifier errors).
Real minutes in the app use the model's predictions; this only checks the rule logic on Client A's transcript."""
import json, sys, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from vaidh.meeting_data import load_split
from vaidh.minutes import build_minutes, minutes_markdown
from vaidh.paths import OUT

m = next(x for x in load_split("public_eval") if "client_a" in x["source_file"])
spans = [{**s, "role": s["label"]} for s in m["spans"]]
mins = build_minutes(spans, m["meeting_date"])
print(minutes_markdown(mins))
for a in mins["actions"]:
    print(a["type"], "|", a["assignee"], "|", a["deadline"], "|", a["status"], "|", a["text"][:60], "| history:", [h["event"] for h in a["history"]])
for p in mins["proposals"]:
    print("PROPOSAL", p["status"], p["text"][:60], [h["event"] for h in p.get("history", [])])
print(mins["summary"])
(OUT / "oracle_minutes_client_a.json").write_text(json.dumps(mins, indent=1, ensure_ascii=False))
