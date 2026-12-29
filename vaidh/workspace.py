"""Document registry, client (matter) isolation, revision handling and a client-scoped cache.

Rules enforced here (everything private goes through Workspace so there is one choke point):
  * public/shared law is visible to every matter;
  * a private document, meeting transcript, generated minutes or cached model output carries a matter_id and is
    only returned to a Workspace for that same matter -> PermissionError otherwise;
  * identical bytes uploaded under another filename are recognised by SHA-256 and stored as an alias;
  * a corrected copy is a new *version* of the same document_id; old citations keep resolving to the version they
    were made against and report that a newer version exists / is active.
"""
import hashlib
import json
import time
from pathlib import Path

from .corpus import read_jsonl
from .extract import extract_page, native_page_text, sentences
from .paths import ART, DATA, PACK

SHARED = "shared"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    return sha256_bytes(Path(p).read_bytes())


class Registry:
    def __init__(self):
        man = json.loads((DATA / "document_manifest.json").read_text(encoding="utf-8"))
        self.records = []      # one per (document_id, version_id, path)
        self.aliases = {}      # sha256 -> [paths that carry identical bytes]
        for r in man["public_raw_documents"]:
            self._add(r["document_id"], r["version_id"], r["path"], SHARED, r.get("language", "en"), r.get("synthetic", False))
        for r in man["private_matter_documents"]:
            self._add(r["document_id"], r["version_id"], r["path"], r["matter_id"], r.get("language", "en"), True,
                      title=r.get("title"), revision_of=r.get("revision_of"))
        self.meetings = []
        for m in read_jsonl(DATA / "meetings" / "meeting_manifest.jsonl"):
            m["owner"] = m.get("matter_id") or SHARED   # transcripts with no matter are public assessment examples
            self.meetings.append(m)
        # active version per (matter, document_id): the manifest marks which copy is current at start
        self.active = {}
        for r in self.records:
            if r["matter_id"] != SHARED and man_active(man, r):
                self.active[(r["matter_id"], r["document_id"])] = r["version_id"]

    def _add(self, document_id, version_id, path, matter_id, language, synthetic, title=None, revision_of=None):
        full = PACK / path
        h = sha256_file(full) if full.exists() else None
        rec = {"document_id": document_id, "version_id": version_id, "path": path, "matter_id": matter_id,
               "language": language, "synthetic": synthetic, "sha256": h, "title": title or Path(path).stem,
               "revision_of": revision_of, "filename": Path(path).name}
        self.records.append(rec)
        self.aliases.setdefault(h, []).append(path)

    # ---- lookups ---------------------------------------------------------------------------
    def versions(self, document_id, matter_id=None):
        return [r for r in self.records if r["document_id"] == document_id and
                (matter_id is None or r["matter_id"] in (matter_id, SHARED))]

    def get(self, document_id, version_id, matter_id):
        for r in self.records:
            if r["document_id"] == document_id and r["version_id"] == version_id and r["path"]:
                self.check_access(r["matter_id"], matter_id, f"{document_id}@{version_id}")
                return r
        raise KeyError(f"unknown document {document_id}@{version_id}")

    def by_path(self, path):
        return next((r for r in self.records if r["path"] == path), None)

    @staticmethod
    def check_access(owner, matter_id, what=""):
        if owner not in (SHARED, matter_id):
            raise PermissionError(f"'{what}' belongs to another client's matter; access denied for {matter_id}")

    def duplicates_of(self, sha):
        return self.aliases.get(sha, [])

    # ---- upload classification ---------------------------------------------------------------
    def classify_upload(self, filename, data, matter_id):
        """Identical / corrected-copy / new. Never exposes other matters' files."""
        h = sha256_bytes(data)
        for r in self.records:
            if r["sha256"] == h:
                try:
                    self.check_access(r["matter_id"], matter_id)
                except PermissionError:
                    break
                same = [x for x in self.records if x["sha256"] == h]
                return {"kind": "identical", "sha256": h, "matches": [x["path"] for x in same],
                        "message": f"Byte-identical to {', '.join(x['filename'] for x in same)} "
                                   f"(document {r['document_id']}, {r['version_id']}); stored as an alias, no new document created."}
        # corrected copy: same title line as an existing visible document, different bytes
        try:
            import pymupdf
            with pymupdf.open(stream=data, filetype="pdf") as d:
                head = d[0].get_text().splitlines()[0].strip().upper()
        except Exception:
            head = ""
        stem = head.rsplit(" V", 1)[0] if " V" in head else head
        for r in self.records:
            if r["matter_id"] in (matter_id,) and (r["title"] or "").upper().rsplit(" V", 1)[0] == stem and stem:
                return {"kind": "corrected_copy", "sha256": h, "revision_of": f"{r['document_id']}@{r['version_id']}",
                        "message": f"Same document as {r['document_id']} with different content: register as a new version; "
                                   f"{r['version_id']} stays available for old citations."}
        return {"kind": "new", "sha256": h, "message": "New document."}

    def select_active(self, matter_id, document_id, version_id):
        self.get(document_id, version_id, matter_id)
        self.active[(matter_id, document_id)] = version_id

    def active_version(self, matter_id, document_id):
        return self.active.get((matter_id, document_id))

    def latest_version(self, matter_id, document_id):
        vs = sorted(r["version_id"] for r in self.records if r["document_id"] == document_id and r["matter_id"] == matter_id)
        return vs[-1] if vs else None


def man_active(man, rec):
    for r in man["private_matter_documents"]:
        if r["document_id"] == rec["document_id"] and r["version_id"] == rec["version_id"]:
            return r.get("active_at_start", False)
    return False


class Workspace:
    """Everything a lawyer working on one matter can see."""

    def __init__(self, matter_id, registry=None):
        self.matter_id = matter_id
        self.reg = registry or Registry()
        self.cache_dir = ART / "cache" / matter_id
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.events = []   # lightweight audit trail (also used for failure diagnostics)

    # ---- documents ----------------------------------------------------------------------------
    def documents(self):
        return [r for r in self.reg.records if r["matter_id"] == self.matter_id]

    def page_text(self, document_id, version_id, page=1):
        rec = self.reg.get(document_id, version_id, self.matter_id)
        res = extract_page(PACK / rec["path"], page, doc_key=f"{document_id}__{version_id}", language=rec["language"])
        return rec, res

    def cite(self, document_id, version_id, start, end, page=1):
        rec, res = self.page_text(document_id, version_id, page)
        return {"document_id": document_id, "version_id": version_id, "page": page, "offset_start": start,
                "offset_end": end, "exact_text": res["text"][start:end], "source_file": rec["path"],
                "offset_representation": res["offset_representation"]}

    def resolve_citation(self, c):
        """Old links open the *cited* version; if a newer one exists the result says so."""
        rec, res = self.page_text(c["document_id"], c["version_id"], c.get("page", 1))
        text = res["text"][c["offset_start"]:c["offset_end"]]
        latest = self.reg.latest_version(self.matter_id, c["document_id"]) if rec["matter_id"] != SHARED else None
        active = self.reg.active_version(self.matter_id, c["document_id"]) if rec["matter_id"] != SHARED else None
        out = {"opened_version": c["version_id"], "text": text, "integrity_ok": (text == c.get("exact_text", text)),
               "source_file": rec["path"], "page": c.get("page", 1)}
        if latest and latest != c["version_id"]:
            out["newer_copy_exists"] = latest
            out["notice"] = (f"This citation opens {c['version_id']} as originally cited. A newer copy ({latest}) exists"
                             + (f" and is the current reply" if active == latest else "") + ".")
        return out

    # ---- meetings ---------------------------------------------------------------------------
    def meetings(self):
        return [m for m in self.reg.meetings if m["owner"] == self.matter_id]

    def meeting_text(self, meeting_id):
        m = next((x for x in self.reg.meetings if x["document_id"] == meeting_id), None)
        if m is None:
            raise KeyError(meeting_id)
        self.reg.check_access(m["owner"], self.matter_id, f"meeting {meeting_id}")
        return (PACK / m["path"]).read_text(encoding="utf-8")

    # ---- client-scoped cache ----------------------------------------------------------------
    def cache_key(self, task, payload, versions=()):
        raw = json.dumps({"m": self.matter_id, "t": task, "p": payload, "v": sorted(versions)}, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    def cache_get(self, task, payload, versions=()):
        f = self.cache_dir / f"{task}-{self.cache_key(task, payload, versions)}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        return None

    def cache_put(self, task, payload, value, versions=()):
        f = self.cache_dir / f"{task}-{self.cache_key(task, payload, versions)}.json"
        f.write_text(json.dumps(value, ensure_ascii=False, default=str), encoding="utf-8")

    def log(self, step, ok, detail=""):
        self.events.append({"t": time.strftime("%H:%M:%S"), "matter": self.matter_id, "step": step, "ok": ok, "detail": detail})
