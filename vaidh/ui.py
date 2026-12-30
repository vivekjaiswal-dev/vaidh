"""Look and feel: CSS and small HTML helpers. Every text that comes from a document is escaped here."""
from html import escape

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="st-"], p, li, label, input, textarea, button { font-family: 'Inter', sans-serif; }
h1, h2, h3, h4, .hero-title, .kpi-v { font-family: 'Fraunces', Georgia, serif !important; letter-spacing: -0.01em; }
/* keep Streamlit's icon font */
[data-testid="stIconMaterial"], span.material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }
.block-container { padding-top: 3.2rem; max-width: 1180px; }
section[data-testid="stSidebar"] { background: #14203A; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] * { color: #EDE7DA !important; }
section[data-testid="stSidebar"] [data-baseweb="select"] * { color: #1B2233 !important; }
.hero { background: linear-gradient(120deg, #14203A 0%, #24365C 70%, #3B4A6B 100%); color: #fff; border-radius: 18px;
        padding: 28px 32px; margin-bottom: 14px; box-shadow: 0 10px 30px rgba(20,32,58,.18); border-bottom: 4px solid #C9A45C; }
.hero-title { font-size: 2.3rem; font-weight: 700; line-height: 1.1; }
.hero-sub { color: #D9DEEA; margin-top: 6px; font-size: 1.02rem; }
.kpis { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 18px; }
.kpi { background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.16); border-radius: 12px; padding: 10px 18px; min-width: 150px; }
.kpi-v { font-size: 1.45rem; color: #F1D9A0; } .kpi-l { font-size: .78rem; color: #D9DEEA; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #DDD6C6; }
.stTabs [data-baseweb="tab"] { padding: 8px 16px; border-radius: 10px 10px 0 0; font-weight: 600; }
.stTabs [aria-selected="true"] { background: #fff; }
.card { background: #fff; border: 1px solid #E5DFD1; border-radius: 14px; padding: 16px 18px; margin-bottom: 10px; box-shadow: 0 2px 8px rgba(20,32,58,.05); }
.card.gold { border-left: 4px solid #C9A45C; } .card.red { border-left: 4px solid #B4473B; } .card.green { border-left: 4px solid #3C7A57; }
.src { display: inline-block; font-size: .74rem; color: #5B6477; background: #F1EEE6; border-radius: 6px; padding: 2px 8px; margin-top: 8px; }
.pill { display: inline-block; font-size: .72rem; font-weight: 600; border-radius: 999px; padding: 2px 10px; margin-left: 6px; }
.pill.red { background: #F8E3E0; color: #9B2F23; } .pill.green { background: #E0F0E6; color: #24603F; }
.pill.gold { background: #F6EBCF; color: #7A5A14; } .pill.blue { background: #E3E9F6; color: #2A4480; }
.label { font-size: .74rem; text-transform: uppercase; letter-spacing: .08em; color: #8C6A2F; font-weight: 600; margin-bottom: 4px; }
.value { font-size: 1.08rem; font-weight: 600; } .quote { color: #5B6477; font-size: .86rem; margin-top: 4px; }
table.cmp { width: 100%; border-collapse: separate; border-spacing: 0; background: #fff; border: 1px solid #E5DFD1; border-radius: 14px; overflow: hidden; }
table.cmp th { background: #14203A; color: #fff; text-align: left; padding: 10px 14px; font-size: .85rem; }
table.cmp td { border-top: 1px solid #EEE9DD; padding: 11px 14px; vertical-align: top; }
.stButton button[kind="primary"] { border-radius: 10px; padding: .55rem 1.6rem; font-weight: 600; }
.foot { text-align: center; color: #7A8092; font-size: .8rem; margin-top: 30px; }
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def pill(text, colour):
    return f'<span class="pill {colour}">{escape(str(text))}</span>'


def hero(title, subtitle, kpis):
    boxes = "".join(f'<div class="kpi"><div class="kpi-v">{escape(str(v))}</div><div class="kpi-l">{escape(l)}</div></div>' for v, l in kpis)
    html(f'<div class="hero"><div class="hero-title">{escape(title)}</div><div class="hero-sub">{escape(subtitle)}</div><div class="kpis">{boxes}</div></div>')


def card(body_html, colour=""):
    html(f'<div class="card {colour}">{body_html}</div>')


def human(value):
    if value is None:
        return "missing"
    if isinstance(value, dict):
        return " ".join(str(v) for v in value.values() if v is not None) or "missing"
    return str(value).replace("_", " ")
