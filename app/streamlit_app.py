"""IED-GCN research website.

Run from the repo folder (it opens in your browser):

    streamlit run app/streamlit_app.py

Three pages: what the research found, a page that draws a landslide risk map for
the study area or for a map you upload, and how it works. No login. Uploaded files
stay in memory and are never saved.
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="IED-GCN landslide risk maps", page_icon="🗺️", layout="wide")

from style import apply_style  # noqa: E402
from views import GITHUB, page_findings, page_method, page_try  # noqa: E402

apply_style("#0f766e", "#2563eb", "#7c3aed")

pages = [
    st.Page(page_findings, title="Findings", icon="📊", default=True),
    st.Page(page_try, title="Try a map", icon="🗺️", url_path="try"),
    st.Page(page_method, title="How it works", icon="🛠️", url_path="method"),
]
st.navigation(pages).run()
with st.sidebar:
    st.caption("Made by Ejjurothu Gowtham")
    st.caption(f"[Code on GitHub]({GITHUB})")
