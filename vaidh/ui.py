"""Look and feel: CSS and small HTML helpers. Every text that comes from a document is escaped here."""
from html import escape

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, p, li, label, input, textarea, button, h1, h2, h3, h4, table, .stMarkdown { font-family: 'Inter', system-ui, sans-serif !important; }
[data-testid="stIconMaterial"], span.material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }
h1 { font-size: 1.5rem !important; font-weight: 700 !important; letter-spacing: -0.02em; padding-bottom: 0 !important; }
h3 { font-size: 1.02rem !important; font-weight: 600 !important; }
footer, #MainMenu, [data-testid="stDecoration"] { display: none; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding: 2.6rem 2.4rem 3rem; max-width: 1200px; }
section[data-testid="stSidebar"] { background: #F7F8FA; border-right: 1px solid #E5E7EB; }
section[data-testid="stSidebar"] .stButton button { justify-content: flex-start; border: 0; border-radius: 8px; padding: .4rem .7rem; font-weight: 500; }
section[data-testid="stSidebar"] .stButton button > div, section[data-testid="stSidebar"] .stButton button > div > span { justify-content: flex-start !important; width: 100%; }
section[data-testid="stSidebar"] .stButton button[kind="tertiary"] { color: #374151; }
section[data-testid="stSidebar"] .stButton button[kind="tertiary"]:hover { background: #ECEEF2; color: #111827; }
section[data-testid="stSidebar"] .stButton button[kind="primary"] { background: #E8EEFC; color: #1D3F9E; font-weight: 600; }
.brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.15rem; margin-bottom: 14px; }
.logo { width: 30px; height: 30px; border-radius: 8px; background: #111827; color: #fff; display: grid; place-items: center; font-size: .95rem; font-weight: 700; }
.who { border-top: 1px solid #E5E7EB; margin-top: 18px; padding-top: 12px; font-size: .84rem; color: #6B7280; }
.who b { color: #111827; display: block; font-size: .9rem; }
.crumb { font-size: .8rem; color: #6B7280; margin-bottom: -4px; }
.lead { color: #6B7280; margin: -4px 0 14px; font-size: .93rem; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 6px 0 18px; }
.stat { border: 1px solid #E5E7EB; border-radius: 10px; padding: 14px 16px; }
.stat .l { font-size: .8rem; color: #6B7280; } .stat .v { font-size: 1.6rem; font-weight: 700; letter-spacing: -0.02em; }
.stat .n { font-size: .76rem; color: #9CA3AF; }
.card { border: 1px solid #E5E7EB; border-radius: 10px; padding: 13px 16px; margin-bottom: 8px; font-size: .92rem; }
.card.red { border-left: 3px solid #D14343; } .card.green { border-left: 3px solid #2E8B57; }
.src { display: block; font-size: .75rem; color: #9CA3AF; margin-top: 6px; }
.pill { display: inline-block; font-size: .72rem; font-weight: 500; border-radius: 6px; padding: 1px 8px; margin: 6px 6px 0 0; }
.pill.red { background: #FDECEC; color: #A32A2A; } .pill.green { background: #E7F5EC; color: #1F6B40; }
.pill.gray { background: #F1F2F5; color: #4B5563; } .pill.blue { background: #E8EEFC; color: #1D3F9E; }
.quote { color: #6B7280; font-size: .83rem; margin-top: 3px; } .value { font-weight: 600; }
table.grid { width: 100%; border-collapse: separate; border-spacing: 0; border: 1px solid #E5E7EB; border-radius: 10px; overflow: hidden; font-size: .9rem; }
table.grid th { background: #F9FAFB; color: #6B7280; font-weight: 500; font-size: .78rem; text-align: left; padding: 9px 14px; border-bottom: 1px solid #E5E7EB; }
table.grid td { padding: 11px 14px; border-bottom: 1px solid #F0F1F4; vertical-align: top; }
table.grid tr:last-child td { border-bottom: 0; }
.signin-title { font-size: 2.1rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1.2; margin: 18px 0 10px; }
.signin-sub { color: #6B7280; max-width: 420px; }
.point { display: flex; gap: 10px; margin-top: 14px; font-size: .92rem; color: #374151; }
.point i { width: 6px; height: 6px; border-radius: 3px; background: #2451C7; margin-top: 9px; flex: none; }
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def brand():
    return '<div class="brand"><div class="logo">V</div>Vaidh</div>'


def pill(text, colour="gray"):
    return f'<span class="pill {colour}">{escape(str(text))}</span>'


def header(crumb, title, lead=""):
    html(f'<div class="crumb">{escape(crumb)}</div>')
    st.title(title)
    if lead:
        html(f'<div class="lead">{escape(lead)}</div>')


def stats(items):
    boxes = "".join(f'<div class="stat"><div class="l">{escape(l)}</div><div class="v">{escape(str(v))}</div><div class="n">{escape(n)}</div></div>'
                    for l, v, n in items)
    html(f'<div class="stats">{boxes}</div>')


def card(body_html, colour=""):
    html(f'<div class="card {colour}">{body_html}</div>')


def table(headers, rows):
    """rows hold ready HTML; escape document text before passing it in."""
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    html(f'<table class="grid"><tr>{head}</tr>{body}</table>')


def human(value):
    if value is None:
        return "missing"
    if isinstance(value, dict):
        return " ".join(str(v) for v in value.values() if v is not None) or "missing"
    return str(value).replace("_", " ")
