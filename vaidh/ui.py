"""Look and feel: CSS and small HTML helpers. Every text that comes from a document is escaped here."""
from html import escape

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, p, li, label, input, textarea, button, h1, h2, h3, h4, table, .stMarkdown { font-family: 'Plus Jakarta Sans', system-ui, sans-serif !important; }
[data-testid="stIconMaterial"], span.material-symbols-rounded, .ms { font-family: 'Material Symbols Rounded' !important; }
.ms { font-weight: 400; font-style: normal; line-height: 1; display: inline-block; white-space: nowrap; font-feature-settings: 'liga'; }
h1 { font-size: 1.65rem !important; font-weight: 800 !important; letter-spacing: -0.025em; padding-bottom: 0 !important; }
h3 { font-size: 1.06rem !important; font-weight: 700 !important; }
footer, #MainMenu, [data-testid="stDecoration"] { display: none; }
header[data-testid="stHeader"] { background: transparent; }
.stApp { background: radial-gradient(900px 420px at 100% -10%, #E6EDFF 0%, rgba(230,237,255,0) 60%), #F6F8FC; }
.block-container { padding: 2.6rem 2.4rem 3rem; max-width: 1200px; }

/* dark side menu */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0E1830 0%, #142447 100%); }
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] * { color: #93A1C4 !important; }
section[data-testid="stSidebar"] .stButton button { justify-content: flex-start; border: 0; border-radius: 10px; padding: .5rem .8rem; font-weight: 500; transition: background .15s; }
section[data-testid="stSidebar"] .stButton button > div, section[data-testid="stSidebar"] .stButton button > div > span { justify-content: flex-start !important; width: 100%; }
section[data-testid="stSidebar"] .stButton button[kind="tertiary"] { color: #C5CEE6; }
section[data-testid="stSidebar"] .stButton button[kind="tertiary"]:hover { background: rgba(255,255,255,.07); color: #fff; }
section[data-testid="stSidebar"] .stButton button[kind="primary"] { background: linear-gradient(90deg, #3563E9, #5B7CFA); color: #fff; font-weight: 700; box-shadow: 0 6px 16px rgba(53,99,233,.35); }
section[data-testid="stSidebar"] .brand { color: #fff; }
.brand { display: flex; align-items: center; gap: 10px; font-weight: 800; font-size: 1.2rem; margin-bottom: 16px; }
.logo { width: 34px; height: 34px; border-radius: 10px; background: linear-gradient(135deg, #3563E9, #8B5CF6); color: #fff; display: grid; place-items: center; }
.who { display: flex; gap: 10px; align-items: center; border-top: 1px solid rgba(255,255,255,.1); margin-top: 20px; padding-top: 14px; font-size: .78rem; color: #93A1C4; }
.who b { color: #fff; display: block; font-size: .88rem; }
.avatar { width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center; font-size: .72rem; font-weight: 700; color: #fff; flex: none; background: #3563E9; }

.crumb { font-size: .8rem; color: #6B7280; margin-bottom: -4px; }
.lead { color: #5B6478; margin: -4px 0 16px; font-size: .95rem; }

/* hero banner */
.banner { position: relative; overflow: hidden; border-radius: 18px; padding: 24px 28px; color: #fff; margin-bottom: 16px;
  background: linear-gradient(115deg, #152452 0%, #2D4BB5 60%, #6D4FD6 100%); box-shadow: 0 14px 34px rgba(40,62,150,.25); }
.banner:after { content: ""; position: absolute; width: 260px; height: 260px; border-radius: 50%; right: -60px; top: -110px; background: rgba(255,255,255,.10); }
.banner:before { content: ""; position: absolute; width: 150px; height: 150px; border-radius: 50%; right: 130px; bottom: -90px; background: rgba(255,255,255,.08); }
.banner .t { font-size: 1.55rem; font-weight: 800; letter-spacing: -0.02em; } .banner .s { color: #D6DEFF; font-size: .93rem; margin-top: 2px; }
.chip { display: inline-flex; gap: 6px; align-items: center; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.2); border-radius: 999px; padding: 4px 12px; font-size: .78rem; margin: 14px 8px 0 0; }

.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 14px; margin: 4px 0 20px; }
.stat { background: #fff; border: 1px solid #E8EBF3; border-radius: 14px; padding: 16px; box-shadow: 0 4px 14px rgba(17,24,39,.05); transition: transform .15s, box-shadow .15s; }
.stat:hover { transform: translateY(-2px); box-shadow: 0 10px 24px rgba(17,24,39,.09); }
.ic { width: 36px; height: 36px; border-radius: 10px; display: grid; place-items: center; font-size: 20px; margin-bottom: 10px; }
.blue .ic, .ic.blue { background: #E8EEFF; color: #2F55D4; } .red .ic, .ic.red { background: #FDEBEC; color: #C73E4A; }
.amber .ic, .ic.amber { background: #FEF3DC; color: #B7791F; } .violet .ic, .ic.violet { background: #F0EAFE; color: #6D46D6; }
.stat .l { font-size: .8rem; color: #6B7280; font-weight: 500; } .stat .v { font-size: 1.75rem; font-weight: 800; letter-spacing: -0.02em; }
.stat .n { font-size: .76rem; color: #9CA3AF; }

.panel { background: #fff; border: 1px solid #E8EBF3; border-radius: 14px; padding: 18px 20px; box-shadow: 0 4px 14px rgba(17,24,39,.05); margin-bottom: 16px; min-height: 190px; }
.panel .h { font-weight: 700; margin-bottom: 12px; }
.bar { margin: 12px 0; font-size: .83rem; color: #4B5563; } .bar .row { display: flex; justify-content: space-between; margin-bottom: 5px; }
.bar .track { height: 10px; border-radius: 6px; background: #EEF1F7; overflow: hidden; } .bar .fill { height: 100%; border-radius: 6px; }
.line { border-left: 2px solid #E3E8F5; margin-left: 6px; padding-left: 18px; }
.event { position: relative; padding-bottom: 14px; font-size: .86rem; } .event:before { content: ""; position: absolute; left: -24px; top: 4px; width: 10px; height: 10px; border-radius: 50%; background: #3563E9; box-shadow: 0 0 0 4px #E8EEFF; }
.event b { display: block; font-size: .8rem; color: #2F55D4; }

.card { background: #fff; border: 1px solid #E8EBF3; border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; font-size: .92rem; box-shadow: 0 2px 8px rgba(17,24,39,.04); }
.card.red { border-left: 4px solid #D9505C; } .card.green { border-left: 4px solid #2F9E68; }
.task { display: flex; gap: 12px; align-items: flex-start; }
.src { display: block; font-size: .75rem; color: #9CA3AF; margin-top: 6px; }
.pill { display: inline-block; font-size: .72rem; font-weight: 600; border-radius: 999px; padding: 2px 10px; margin: 6px 6px 0 0; }
.pill.red { background: #FDEBEC; color: #A8323D; } .pill.green { background: #E4F5EC; color: #1F7048; }
.pill.gray { background: #F1F3F8; color: #4B5563; } .pill.blue { background: #E8EEFF; color: #26429F; }
.quote { color: #6B7280; font-size: .83rem; margin-top: 3px; } .value { font-weight: 700; }
table.grid { width: 100%; background: #fff; border-collapse: separate; border-spacing: 0; border: 1px solid #E8EBF3; border-radius: 14px; overflow: hidden; font-size: .9rem; box-shadow: 0 4px 14px rgba(17,24,39,.05); }
table.grid th { background: #F1F4FC; color: #47517A; font-weight: 700; font-size: .76rem; text-align: left; padding: 11px 14px; }
table.grid td { padding: 12px 14px; border-top: 1px solid #EEF1F7; vertical-align: top; }
.stButton button[kind="primary"], .stFormSubmitButton button { border-radius: 10px; font-weight: 700; }
[data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border-radius: 14px; }

/* sign in */
.showcase { border-radius: 22px; padding: 34px 34px 30px; color: #fff; background: linear-gradient(140deg, #0E1830 0%, #243F9C 62%, #6D4FD6 100%); box-shadow: 0 24px 50px rgba(30,45,120,.3); }
.showcase .brand { color: #fff; }
.signin-title { font-size: 2rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.22; margin: 14px 0 10px; }
.signin-sub { color: #CDD6FF; font-size: .93rem; }
.point { display: flex; gap: 10px; align-items: center; margin-top: 13px; font-size: .9rem; color: #EEF1FF; } .point .ms { font-size: 19px; color: #A9BCFF; }
.preview { background: #fff; color: #111827; border-radius: 14px; padding: 14px 16px; margin-top: 22px; font-size: .83rem; box-shadow: 0 14px 30px rgba(0,0,0,.25); }
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def icon(name):
    return f'<span class="ms">{escape(name)}</span>'


def brand():
    return f'<div class="brand"><div class="logo">{icon("balance")}</div>Vaidh</div>'


def pill(text, colour="gray"):
    return f'<span class="pill {colour}">{escape(str(text))}</span>'


def initials(name):
    return "".join(w[0] for w in str(name).split()[:2]).upper() or "?"


def header(crumb, title, lead=""):
    html(f'<div class="crumb">{escape(crumb)}</div>')
    st.title(title)
    if lead:
        html(f'<div class="lead">{escape(lead)}</div>')


def banner(title, subtitle, chips):
    """chips: [(icon name, text)]"""
    tags = "".join(f'<span class="chip">{icon(i)} {escape(t)}</span>' for i, t in chips)
    html(f'<div class="banner"><div class="t">{escape(title)}</div><div class="s">{escape(subtitle)}</div>{tags}</div>')


def stats(items):
    """items: (label, value, note) or (label, value, note, icon name, colour)"""
    boxes = ""
    for label, value, note, *look in items:
        name, colour = look if look else ("insights", "blue")
        boxes += (f'<div class="stat {colour}"><div class="ic">{icon(name)}</div><div class="l">{escape(label)}</div>'
                  f'<div class="v">{escape(str(value))}</div><div class="n">{escape(note)}</div></div>')
    html(f'<div class="stats">{boxes}</div>')


def bars(title, rows):
    """rows: [(label, number, shown text, css colour)], drawn relative to the largest number."""
    top = max((n for _, n, _, _ in rows), default=0) or 1
    body = "".join(f'<div class="bar"><div class="row"><span>{escape(l)}</span><b>{escape(s)}</b></div>'
                   f'<div class="track"><div class="fill" style="width:{100 * n / top:.0f}%;background:{c}"></div></div></div>' for l, n, s, c in rows)
    html(f'<div class="panel"><div class="h">{escape(title)}</div>{body}</div>')


def timeline(title, events):
    """events: [(when, what)]"""
    body = "".join(f'<div class="event"><b>{escape(w)}</b>{escape(t)}</div>' for w, t in events) or '<span class="quote">No dated items.</span>'
    html(f'<div class="panel"><div class="h">{escape(title)}</div><div class="line">{body}</div></div>')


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
