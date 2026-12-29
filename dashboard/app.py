"""The public page: a rally video with its analysis beside it, whole matches rally by rally, and how professional players play.

Run it from the repo's root: uv run streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))  # on Streamlit's servers the project itself isn't installed


@st.cache_resource(show_spinner=False)
def files_in_use() -> dict[str, int]:
    return {}


def forget_old_files() -> None:
    """Streamlit's servers pull an update without restarting: files imported or cached before it would stay in use."""
    now = {str(f): f.stat().st_mtime_ns for folder in (HERE, SRC) for f in folder.rglob("*") if f.is_file() and "__pycache__" not in f.parts}
    if files_in_use() == now:
        return
    ours = {"badminton_analyzer", *(f.stem for f in HERE.glob("*.py"))}
    for name in [n for n in sys.modules if n.split(".")[0] in ours]:
        del sys.modules[name]
    st.cache_data.clear()
    files_in_use().clear()
    files_in_use().update(now)


forget_old_files()

st.set_page_config(page_title="Badminton rally analyzer", page_icon="🏸", layout="wide")
st.html("""<style>
.stMainBlockContainer { padding-top: 3.9rem; max-width: 1360px; }
.stMainBlockContainer h1 { padding: 0; }
.stPageLink a { padding: 0; } .stPageLink a:hover { background: none; } .stPageLink p { font-weight: 600; text-decoration: underline; }
</style>""")  # a laptop screen then shows the whole rally view
st.navigation([st.Page("rally_page.py", title="Rally video", default=True), st.Page("matches_page.py", title="Full matches", url_path="matches"),
               st.Page("players_page.py", title="Pro players", url_path="players")],
              position="top").run()
