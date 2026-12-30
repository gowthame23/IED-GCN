"""Page styling for the website: fonts, a coloured banner at the top of each page, card-style
stat boxes and charts, and gentle entrance animations.

Only looks change here. Everything is plain CSS on top of normal Streamlit elements, so the
pages work the same if a Streamlit update ignores some of it. All animation stops for
visitors whose device asks for reduced motion.
"""

import html

import streamlit as st

_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root { --a1: %(a1)s; --a2: %(a2)s; --a3: %(a3)s; }

.stApp, .stMarkdown, .stCaption, label, button, input, textarea { font-family: Inter, system-ui, sans-serif; }
h1, h2, h3 { font-family: "Space Grotesk", Inter, sans-serif !important; letter-spacing: -0.01em; }
.stMainBlockContainer { padding-top: 4.8rem; }

/* ---------- banner at the top of each page ---------- */
.st-key-hero {
  position: relative; overflow: hidden; isolation: isolate;
  padding: 2.1rem 2.2rem 1.7rem !important; border-radius: 22px; margin-bottom: 0.6rem;
  background: linear-gradient(120deg, var(--a1), var(--a2), var(--a3), var(--a1));
  background-size: 300%% 300%%;
  animation: heroShift 16s ease-in-out infinite, rise .8s cubic-bezier(.2,.7,.2,1) both;
  box-shadow: 0 24px 50px -28px var(--a1);
}
.st-key-hero::before, .st-key-hero::after {
  content: ""; position: absolute; z-index: -1; border-radius: 50%%; filter: blur(30px); opacity: .45;
  background: rgba(255,255,255,.5); pointer-events: none;
}
.st-key-hero::before { width: 260px; height: 260px; right: -60px; top: -90px; animation: drift 12s ease-in-out infinite alternate; }
.st-key-hero::after { width: 180px; height: 180px; left: 30%%; bottom: -120px; opacity: .25; animation: drift 15s ease-in-out infinite alternate-reverse; }
.st-key-hero h1 { color: #fff !important; font-size: clamp(1.9rem, 3.6vw, 2.7rem) !important; line-height: 1.12; padding-bottom: .2rem; }
.st-key-hero p, .st-key-hero li, .st-key-hero .stMarkdown { color: rgba(255,255,255,.93) !important; }
.st-key-hero a { color: #fff !important; text-decoration: underline; text-underline-offset: 3px; }
.st-key-hero .stCaption, .st-key-hero .stCaption *, .st-key-hero [data-testid="stCaptionContainer"], .st-key-hero [data-testid="stCaptionContainer"] * { color: rgba(255,255,255,.85) !important; }
.st-key-hero [data-testid="stHeaderActionElements"] { display: none; }
.hero-tag {
  display: inline-block; padding: .28rem .75rem; border-radius: 999px; font-size: .78rem; font-weight: 600;
  letter-spacing: .04em; color: #fff; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
  backdrop-filter: blur(6px);
}

/* stat boxes inside the banner: frosted glass */
.st-key-hero [data-testid="stMetric"] {
  background: rgba(255,255,255,.14) !important; border: 1px solid rgba(255,255,255,.28) !important;
  box-shadow: none !important; backdrop-filter: blur(8px);
}
.st-key-hero [data-testid="stMetric"] * { color: #fff !important; }
.st-key-hero [data-testid="stMetric"] svg { color: #fff !important; stroke: #fff !important; fill: none !important; opacity: .9; }

/* ---------- stat boxes ---------- */
[data-testid="stMetric"] {
  background: #fff; border: 1px solid #e2e8f0; border-radius: 16px; padding: .9rem 1.1rem;
  box-shadow: 0 6px 20px -14px rgba(15,23,42,.35);
  transition: transform .3s cubic-bezier(.2,.7,.2,1), box-shadow .3s;
  animation: rise .7s cubic-bezier(.2,.7,.2,1) both;
}
[data-testid="stMetric"]:hover { transform: translateY(-4px); box-shadow: 0 16px 30px -16px rgba(15,23,42,.45); }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *, [data-testid="stMetricValue"], [data-testid="stMetricValue"] * { white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
[data-testid="stMetricValue"] { font-family: "Space Grotesk", Inter, sans-serif; font-weight: 600; }
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] { animation-delay: .08s; }
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] { animation-delay: .16s; }
[data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] { animation-delay: .24s; }

/* ---------- section headings: coloured bar on the left ---------- */
.stMainBlockContainer h3 { position: relative; padding-left: 16px !important; }
.stMainBlockContainer h3::before {
  content: ""; position: absolute; left: 0; top: .25em; bottom: .25em; width: 5px; border-radius: 4px;
  background: linear-gradient(180deg, var(--a1), var(--a2));
}

/* ---------- charts, images, tables as soft cards ---------- */
[data-testid="stPlotlyChart"], [data-testid="stImage"] img, [data-testid="stDataFrame"] {
  border-radius: 16px; overflow: hidden;
}
[data-testid="stPlotlyChart"] {
  background: #fff; border: 1px solid #e2e8f0; padding: .4rem .5rem;
  box-shadow: 0 10px 30px -22px rgba(15,23,42,.4);
  animation: rise .8s cubic-bezier(.2,.7,.2,1) both;
  transition: box-shadow .3s;
}
[data-testid="stPlotlyChart"]:hover { box-shadow: 0 18px 40px -22px rgba(15,23,42,.5); }
[data-testid="stImage"] img { box-shadow: 0 14px 34px -22px rgba(15,23,42,.6); }

/* divider: soft coloured line */
hr { border: none !important; height: 2px !important; border-radius: 2px;
     background: linear-gradient(90deg, transparent, var(--a2), transparent) !important; opacity: .45; margin: 2rem 0 !important; }

/* notes and expanders */
[data-testid="stAlert"] { border-radius: 14px; }
[data-testid="stExpander"] details { border-radius: 14px; }

/* ---------- buttons and upload box ---------- */
.stButton button, .stDownloadButton button {
  border-radius: 12px; font-weight: 600; transition: transform .2s, box-shadow .2s, border-color .2s;
}
.stButton button:hover, .stDownloadButton button:hover {
  transform: translateY(-2px); border-color: var(--a1); color: var(--a1);
  box-shadow: 0 10px 22px -14px var(--a1);
}
[data-testid="stFileUploaderDropzone"] {
  border: 2px dashed color-mix(in srgb, var(--a1) 45%%, #cbd5e1); border-radius: 16px;
  background: color-mix(in srgb, var(--a2) 6%%, #fff); transition: background .25s, border-color .25s;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--a1); background: color-mix(in srgb, var(--a2) 12%%, #fff); }
[data-testid="stRadio"] label { transition: color .2s; }

/* ---------- side menu ---------- */
[data-testid="stSidebar"] { background: linear-gradient(180deg, color-mix(in srgb, var(--a2) 10%%, #fff), #f8fafc 60%%); }
[data-testid="stSidebarNavLink"] { border-radius: 12px; transition: background .2s, transform .2s; }
[data-testid="stSidebarNavLink"]:hover { transform: translateX(3px); }

/* ---------- motion ---------- */
@keyframes rise { from { opacity: 0; transform: translateY(18px); } to { opacity: 1; transform: none; } }
@keyframes heroShift { 0%%, 100%% { background-position: 0%% 50%%; } 50%% { background-position: 100%% 50%%; } }
@keyframes drift { to { transform: translate(-60px, 40px) scale(1.2); } }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
"""


def apply_style(a1: str, a2: str, a3: str) -> None:
    """Add the site's styles. a1..a3 are the banner's three colours (a1 is the main one)."""
    st.html(f"<style>{_CSS % {'a1': a1, 'a2': a2, 'a3': a3}}</style>")


def hero():
    """Container for the coloured banner at the top of a page (title, intro and stat boxes)."""
    return st.container(key="hero")


def tag(text: str) -> None:
    """Small label at the top of the banner."""
    st.html(f'<span class="hero-tag">{html.escape(text)}</span>')
