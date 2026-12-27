"""The first page: a rally plays with what the analysis saw drawn on it, and the numbers beside it follow along."""
import json
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
REPO = "https://github.com/Alb138/badminton-rally-analyzer"
FOOTAGE = "https://hackmd.io/@TUIK/rJkRW54cU"
UPLOAD_PAGE = "https://huggingface.co/spaces/Alb138/badminton-rally-analyzer"
UPLOAD_FRAME = "https://alb138-badminton-rally-analyzer.hf.space"  # the same page without Hugging Face's header

rally_view = st.components.v2.component("rally_view", **{
    kind: (HERE / "rally_view" / f"view.{kind}").read_text(encoding="utf-8") for kind in ("html", "css", "js")})

st.title("Badminton rally analyzer")
st.markdown("It follows the shuttle and both players through a rally, names the shots it finds and adds up how far each player runs.")
rally_view(data={"rallies": json.loads((HERE / "static" / "rallies" / "rallies.json").read_text(encoding="utf-8"))}, key="rally")
st.caption(f"On professional matches it finds about 6 in 10 shots, so a rally usually had more than it shows, and some names are wrong. "
           f"Distances are estimates. None of the models trained on these matches. [How well it works]({REPO}#readme). "
           f"Footage: [NYCU Shuttlecock Trajectory Dataset]({FOOTAGE}).")

st.header("Analyze your own rally")
st.markdown("Upload a clip of up to 20 seconds, filmed from behind the court, and click the four corners of the court. You get the marked "
            "video with a report beside it, usually within half a minute.")
if st.button("Upload a clip", type="primary"):
    st.session_state["upload"] = True
if st.session_state.get("upload"):  # it loads another site, so only when asked for
    st.markdown("Open the tab **Analyze your own clip** below to choose your video.")
    st.caption(f"This part runs on Hugging Face's shared graphics cards, which give each visitor a few free runs a day. If yours are used "
               f"up, log in on the [full page]({UPLOAD_PAGE}).")
    st.iframe(UPLOAD_FRAME, height=1100)

st.header("How the pros play")
st.markdown("Pick a professional player to see where their shots land, or compare two of them, from 44 matches labelled by hand.")
st.page_link("players_page.py", label="See the pro players")
