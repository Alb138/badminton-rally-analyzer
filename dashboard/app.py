"""The public page: a rally video with its analysis beside it, whole matches rally by rally, and how professional players play.

Run it from the repo's root: uv run streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # on Streamlit's servers the project itself isn't installed

st.set_page_config(page_title="Badminton rally analyzer", page_icon="🏸", layout="wide")
st.html("""<style>
.stMainBlockContainer { padding-top: 3.9rem; max-width: 1360px; }
.stMainBlockContainer h1 { padding: 0; }
.stPageLink a { padding: 0; } .stPageLink a:hover { background: none; } .stPageLink p { font-weight: 600; text-decoration: underline; }
</style>""")  # a laptop screen then shows the whole rally view
st.navigation([st.Page("rally_page.py", title="Rally video", default=True), st.Page("matches_page.py", title="Full matches", url_path="matches"),
               st.Page("players_page.py", title="Pro players", url_path="players")],
              position="top").run()
