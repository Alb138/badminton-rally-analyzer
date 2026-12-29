"""The first page: a rally plays with what the analysis saw drawn on it, and the numbers beside it follow along."""
import json
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
REPO = "https://github.com/Alb138/badminton-rally-analyzer"
FOOTAGE = "https://hackmd.io/@TUIK/rJkRW54cU"

rally_view = st.components.v2.component("rally_view", **{
    kind: (HERE / "rally_view" / f"view.{kind}").read_text(encoding="utf-8") for kind in ("html", "css", "js")})

st.title("Badminton rally analyzer")
st.markdown("It follows the shuttle and both players through a rally, names the shots it finds and adds up how far each player runs.")
rally_view(data={"rallies": json.loads((HERE / "static" / "rallies" / "rallies.json").read_text(encoding="utf-8"))}, key="rally")
st.caption(f"On professional matches it finds about 97% of shots and names 87% of them right, so expect a wrong name here and there. "
           f"Distances are estimates. None of the models trained on these matches. [How well it works]({REPO}#readme). "
           f"Footage: [NYCU Shuttlecock Trajectory Dataset]({FOOTAGE}).")

st.header("Whole matches")
st.markdown("Follow twelve professional matches rally by rally, with every shot and metre the computer found.")
st.page_link("matches_page.py", label="See the full matches")

st.header("How the pros play")
st.markdown("Pick a professional player to see where their shots land, or compare two of them, from 44 matches labelled by hand.")
st.page_link("players_page.py", label="See the pro players")
