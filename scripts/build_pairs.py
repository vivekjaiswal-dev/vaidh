"""Builds training_data/relevance_pairs.jsonl from hand-made label decisions below.

Method: for each question I read candidate passages from TRAIN-split judgments (BM25 candidates via scripts/pair_candidates.py,
full text via scripts/show_chunks.py), decided 1/0 by reading the passage in context, wrote the reason, and dropped
unclear passages (e.g. chunks cut before the answer). This script only materialises those decisions with exact text and
offsets, and asserts the leak / split rules. Passage = corpus chunk (document_id, start, end are code-point offsets).
"""
import json, sys, io
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from vaidh.corpus import load_chunks, load_documents, load_splits
from vaidh.paths import TRAIN_DATA
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair_candidates import forbidden_docs

R, H, E = "relevant", "hard_negative", "easy_negative"
# (qid, split, question, [(doc_prefix#chunk, label, kind, reason)])
SPEC = [
 ("T01", "train", "Does one party's repudiation of a contract put an end to the arbitration clause contained in it?", [
   ("f779#0014", 1, R, "Describes Heyman v Darwins: repudiation of a contract by one party did not annul the arbitration clause."),
   ("f779#0017", 0, H, "Same arbitration discussion, but about contracts never concluded or set aside for fraud, not repudiation."),
   ("2a02#0009", 0, H, "Arbitration clause passage, but about whether the notice must list all disputes (Clause 27.1)."),
   ("f779#0046", 0, H, "Same judgment, but about assigning a claim for damages."),
   ("73f8#0010", 0, E, "Interest rate on a money decree; unrelated."),
 ]),
 ("T02", "train", "Can a claim for damages for breach of a contract be assigned to another person?", [
   ("f779#0046", 1, R, "States a mere claim for damages for breach cannot be assigned, unlike benefits under the agreement."),
   ("f779#0014", 0, H, "Same judgment; about the arbitration clause surviving repudiation, not assignment."),
   ("5114#0011", 0, E, "Limitation: exclusion of time for an earlier suit."),
   ("f0f1#0025", 0, E, "Burden of proof of fraud / undue influence."),
   ("73f8#0007", 0, E, "Section 34 CPC on interest."),
 ]),
 ("T03", "train", "If a contract is voidable for fraud or misrepresentation and has been avoided, is the arbitration clause in it still binding?", [
   ("f779#0020", 1, R, "Where the contract is voidable ab initio (fraud, misrepresentation, mistake) and avoided, parties escape its terms including the arbitration clause unless the clause is wide enough."),
   ("f779#0017", 1, R, "A claim to set aside a contract for fraud, duress or error cannot be referred under an arbitration clause in that contract."),
   ("f0f1#0024", 0, H, "Mentions fraud and misrepresentation but is about who bears the burden of proof."),
   ("4b46#0008", 0, H, "Mentions agreements void or voidable under the Contract Act but concerns recording a compromise in a suit (Order 23)."),
   ("f779#0046", 0, H, "Same judgment; about assignment of a damages claim."),
   ("5114#0003", 0, E, "Facts of a limitation dispute."),
 ]),
 ("T04", "train", "When does the limitation period begin for a suit seeking a declaration that the termination of a lease was invalid?", [
   ("7376#0025", 1, R, "Article 58: three years from when the right to sue first accrues; explains the meaning of right to sue."),
   ("7376#0030", 1, R, "The right to sue first accrues once; successive violations do not give a fresh period."),
   ("5114#0011", 0, H, "Limitation topic, but about excluding time spent in an earlier proceeding (Section 14), not the starting point."),
   ("5114#0003", 0, H, "Limitation topic, but background facts of a plea for exclusion of time."),
   ("73f8#0010", 0, E, "Interest rate on a money decree."),
 ]),
 ("T05", "train", "Can the time spent prosecuting an earlier suit, withdrawn with permission to sue again, be excluded when computing limitation for the fresh suit?", [
   ("5114#0011", 1, R, "Order 23 Rule 2: bound by limitation as if the first suit had not been instituted; quotes Section 14 exclusion conditions."),
   ("5114#0003", 0, H, "States the plaintiffs' plea for exclusion but gives no legal answer."),
   ("7376#0025", 0, H, "Limitation, but Article 58 start of period, not exclusion of time."),
   ("7376#0030", 0, H, "Limitation, but when the right to sue first accrues."),
   ("f779#0014", 0, E, "Arbitration clause after repudiation."),
   ("2a02#0003", 0, E, "Arbitrator's ruling on scope of an arbitration notice."),
 ]),
 ("T06", "train", "Must a notice invoking arbitration state every point of dispute and the amount claimed?", [
   ("2a02#0009", 1, R, "Records the submission that Clause 27.1 requires the notice to specify all disputes and amounts at invocation (a party's argument)."),
   ("2a02#0003", 1, R, "The arbitrator held the notice was not confined to termination and also covered the ban, dismissing the Section 16 objection."),
   ("f779#0014", 0, H, "Arbitration clause law, but about repudiation of the contract."),
   ("f779#0017", 0, H, "Arbitration clause law, but about void or avoided contracts."),
   ("73f8#0007", 0, E, "Interest under Section 34 CPC."),
   ("4617#0045", 0, E, "General Clauses Act and repeal."),
 ]),
 ("T07", "train", "Who must prove allegations of fraud, misrepresentation or undue influence?", [
   ("f0f1#0024", 1, R, "Burden is normally on the party alleging fraud, undue influence or misrepresentation; exception for fiduciary relationships begins."),
   ("f0f1#0025", 1, R, "Where one party is in active confidence, the dominant party must prove good faith."),
   ("f779#0020", 0, H, "Mentions fraud and misrepresentation but concerns effect on an arbitration clause."),
   ("4b46#0008", 0, H, "Mentions voidable agreements but concerns recording a compromise."),
   ("7376#0025", 0, E, "Limitation Article 58."),
   ("73f8#0010", 0, E, "Interest rate."),
 ]),
 ("T08", "train", "On what principle is the rate of pendente lite and future interest fixed on a money decree?", [
   ("73f8#0007", 1, R, "Section 34 CPC: interest at a reasonable rate on the principal; discretion must be exercised judicially."),
   ("73f8#0010", 1, R, "Courts held 9% reasonable; an exorbitant rate for pendente lite and future interest was reduced."),
   ("e0d3#0006", 0, H, "About a settlement and a plea to reduce the rate; states no principle for fixing it."),
   ("5114#0011", 0, E, "Limitation."),
   ("f779#0046", 0, E, "Assignment of damages claims."),
   ("7376#0030", 0, E, "Limitation: right to sue first accrues."),
 ]),
 ("T09", "train", "Does repeal of an Act affect legal proceedings already pending under it?", [
   ("4617#0045", 1, R, "Introduces Section 6 of the General Clauses Act: repeal does not revive or affect what was done under the repealed law."),
   ("4617#0046", 1, R, "Section 6(b)-(e): repeal does not affect rights, liabilities, remedies or legal proceedings under the repealed enactment."),
   ("4617#0047", 1, R, "Concludes pending proceedings continue as if the repealing Act had not been passed."),
   ("73f8#0007", 0, H, "Quotes statutory text (Section 34 CPC) but about interest."),
   ("4b46#0008", 0, H, "Quotes a procedural rule (Order 23) about compromise."),
   ("f779#0014", 0, E, "Arbitration clause."),
 ]),
 ("V01", "val", "After a decree for specific performance, can the vendor apply to have the contract rescinded if the purchaser does not pay within the time allowed?", [
   ("1b27#0006", 1, R, "Section 28(1): vendor may apply in the same suit to rescind if purchaser does not pay within the period allowed."),
   ("1b27#0007", 1, R, "Continues Section 28(1): on application the court may rescind as to the defaulting party or altogether."),
   ("1b27#0005", 0, H, "Same Act and judgment, but Section 16 readiness and willingness."),
   ("1b27#0014", 0, H, "Same judgment, but time not being of the essence and reasonable time."),
   ("c3a5#0041", 0, E, "Evidence Act Section 27."),
   ("bb8a#0041", 0, E, "Takeover regulations public offer."),
 ]),
 ("V02", "val", "When a contract is rescinded under Section 28, what must happen to possession and any earnest money?", [
   ("1b27#0008", 1, R, "Section 28(2): restore possession, pay rents and profits, refund earnest money or deposit if justice requires."),
   ("1b27#0005", 0, H, "Section 16 readiness and willingness, not consequences of rescission."),
   ("1b27#0014", 0, H, "Time not the essence; reasonable time to perform."),
   ("122e#0021", 0, E, "Trade union membership dispute."),
   ("c3a5#0041", 0, E, "Evidence Act Section 27."),
 ]),
 ("V03", "val", "Even where time is not of the essence of the contract, must the buyer perform within a reasonable time to obtain specific performance?", [
   ("1b27#0014", 1, R, "Even where time is not of the essence, the plaintiff must perform his part in reasonable time considering all circumstances."),
   ("1b27#0006", 0, H, "Section 28 rescission text, not the reasonable-time rule."),
   ("1b27#0005", 0, H, "Section 16 readiness and willingness requirement."),
   ("1b27#0008", 0, H, "Consequences of rescission (possession, earnest money)."),
   ("bb8a#0041", 0, E, "Takeover regulations."),
 ]),
 ("V04", "val", "How is loss of future earning capacity assessed when a claimant loses a hand but continues in government service?", [
   ("e821#0013", 1, R, "Gives the example: a clerk in government service who loses a hand suffers far less loss of earning capacity than a driver."),
   ("e821#0014", 1, R, "Continues: little or no award for lost future earnings if the claimant stays in service; limited award if moved to a lesser post."),
   ("e821#0004", 0, H, "Same case, but the facts of the tribunal's award and the notional income used."),
   ("e821#0011", 0, H, "Same case, but the general just-compensation principle, not this scenario."),
   ("122e#0021", 0, E, "Trade union membership."),
   ("bb8a#0041", 0, E, "Takeover regulations."),
 ]),
 ("V05", "val", "Is an order terminating a government servant's service a dismissal if it causes loss of benefits already earned?", [
   ("fd3f#0021", 1, R, "The test for dismissal/removal is whether the order involves loss of benefits previously earned."),
   ("fd3f#0020", 1, R, "Dismissal is penal because it forfeits pension earned for past service; retirement is not punishment."),
   ("2b81#0083", 0, H, "Service rules of a corporation about advances and interest; employment context but not dismissal."),
   ("122e#0021", 0, H, "Labour-law context (union membership) but a different issue."),
   ("c3a5#0041", 0, E, "Evidence Act Section 27."),
 ]),
]


def main():
    chunks = load_chunks(); docs = load_documents(); splits = load_splits()
    bad = forbidden_docs()
    index = {}
    for c in chunks:
        index[(c["document_id"][3:7], c["chunk_id"].split("#")[1])] = c
    rows = []
    for qid, split, question, items in SPEC:
        fam_of_q = None
        for pi, (ref, label, kind, reason) in enumerate(items):
            pre, num = ref.split("#")
            c = index[(pre, num)]
            d = docs[c["document_id"]]
            assert splits[c["document_id"]]["split"] == "train", ref
            assert c["document_id"] not in bad, f"public/leaky document {ref}"
            assert d["text"][c["start"]:c["end"]] == c["text"]
            if label == 1 and fam_of_q is None:
                fam_of_q = d["case_family_id"]
            rows.append({"pair_id": f"{qid}-{pi + 1:02d}", "question_id": qid, "split": split, "question": question,
                         "passage": c["text"], "document_id": c["document_id"], "case_family_id": d["case_family_id"],
                         "offset_start": c["start"], "offset_end": c["end"], "passage_id": c["chunk_id"],
                         "label": label, "kind": kind, "reason": reason, "title": d["title"],
                         "checked": "full passage read in context by the author; unclear chunks dropped"})
    # ---- guards ----
    keys = [(r["question_id"], r["document_id"], r["offset_start"]) for r in rows]
    assert len(keys) == len(set(keys)), "duplicate (question, passage) rows"
    famsplit = defaultdict(set)
    for r in rows:
        famsplit[r["case_family_id"]].add(r["split"])
    assert all(len(s) == 1 for s in famsplit.values()), "a case family appears in both train and validation rows"
    passsplit = defaultdict(set)
    for r in rows:
        passsplit[r["passage_id"]].add(r["split"])
    assert all(len(s) == 1 for s in passsplit.values()), "a passage is shared between train and validation"
    for q in {r["question_id"] for r in rows}:
        labs = {r["label"] for r in rows if r["question_id"] == q}
        assert labs == {0, 1}, q
        assert any(r["kind"] == H for r in rows if r["question_id"] == q), f"{q} has no hard negative"
    out = TRAIN_DATA / "relevance_pairs.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    by = Counter(r["split"] for r in rows)
    qfam = {}
    for r in rows:
        if r["label"] == 1:
            qfam.setdefault(r["question_id"], r["case_family_id"])
    print("rows", len(rows), dict(by), "| questions", len({r['question_id'] for r in rows}),
          "| positive/negative", Counter(r["label"] for r in rows), "| kinds", dict(Counter(r["kind"] for r in rows)))
    tr = {q: f for q, f in qfam.items() if q.startswith("T")}; va = {q: f for q, f in qfam.items() if q.startswith("V")}
    print("train questions", len(tr), "from", len(set(tr.values())), "families | val questions", len(va), "from", len(set(va.values())), "families")
    print("question->family", qfam)


if __name__ == "__main__":
    main()
