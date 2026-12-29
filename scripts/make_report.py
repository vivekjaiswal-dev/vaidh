"""Renders docs/REPORT.html -> docs/Technical_Report.pdf (must be <= 2 pages)."""
import sys
from pathlib import Path
import pymupdf
ROOT = Path(__file__).resolve().parent.parent
html = (ROOT / "docs" / "REPORT.html").read_text(encoding="utf-8")
css = "body{font-family:sans-serif;font-size:8.6pt;line-height:1.28} h1{font-size:13pt;margin:0 0 2pt} h2{font-size:9.6pt;margin:6pt 0 1pt;color:#7a1f2b} p,li{margin:1pt 0} table{border-collapse:collapse;width:100%} td,th{border:0.5pt solid #999;padding:1.5pt 3pt;font-size:8pt;text-align:left} ul{margin:1pt 0 1pt 10pt}"
out = ROOT / "docs" / "Technical_Report.pdf"
mediabox = pymupdf.paper_rect("a4")
where = mediabox + (36, 32, -36, -32)
writer = pymupdf.DocumentWriter(str(out))
story = pymupdf.Story(html=html, user_css=css)
more = 1
pages = 0
while more:
    dev = writer.begin_page(mediabox)
    more, _ = story.place(where)
    story.draw(dev)
    writer.end_page()
    pages += 1
writer.close()
print("pages:", pages, "->", out)
sys.exit(0 if pages <= 2 else 1)
