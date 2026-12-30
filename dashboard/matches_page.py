"""The second page: twelve whole matches as the video analysis saw them, rally by rally."""
import json
from pathlib import Path

import streamlit as st

import match_charts as charts
import views

HERE = Path(__file__).parent
FOLDER = HERE / "static" / "matches"
REPO = "https://github.com/Alb138/badminton-rally-analyzer"
SHUTTLESET = "https://github.com/wywyWang/CoachAI-Projects"

match_view = st.components.v2.component("match_view", **{
    kind: (HERE / "match_view" / f"view.{kind}").read_text(encoding="utf-8") for kind in ("html", "css", "js")})


@st.cache_data
def listed() -> dict:
    """Title -> the match's file and its line of matches.csv, newest first."""
    known = {m.match_id: m for m in views.load(HERE / "data").matches.itertuples(index=False)}
    ids = json.loads((FOLDER / "matches.json").read_text(encoding="utf-8"))
    return {views.match_title(known[i["match_id"]]): i["id"] for i in ids}


@st.cache_data
def load(match_id: str) -> dict:
    return charts.load(FOLDER / f"{match_id}.json")


st.title("Full matches")
st.markdown("Twelve professional matches as the computer saw them on video: how both players moved and which shots they hit. "
            "Pick a rally to watch it, with both players seen from above beside the video.")
matches = listed()
chosen = matches[st.selectbox("Match", list(matches), key="full_match")]
match = load(chosen)
names = tuple(views.name(p) for p in match["players"])
match_view(data={"id": chosen, "names": list(names), "games": match["games"]}, key="match")
st.caption("The shuttle is drawn straight from one player to the other, because one camera can't tell how high it flies.")

games = sorted({r["game"] for r in match["rallies"]})
part = st.segmented_control("Numbers for", ["Whole match", *(f"Game {g}" for g in games)], default="Whole match", key="part", required=True)
rallies = charts.of_game(match, None if part == "Whole match" else int(part[-1]))
left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown("**Where they stood**")
    st.caption("Each player's own half during rallies, seen from behind them, net at the top. Darker means more time there.")
    for column, name, chart in zip(st.columns(2, gap="medium"), names, charts.standing_maps(rallies)):
        column.markdown(name)
        column.altair_chart(chart, width="content")
with right:
    st.markdown("**Shots they played**")
    st.caption("Share of each player's shots after the serve.")
    st.html(views.legend(names, charts.COLOURS))
    st.altair_chart(charts.shot_chart(rallies, names), width="stretch")

st.markdown("**Game by game**")
st.dataframe(charts.game_table(match, names), hide_index=True, width="stretch")
hidden, missing, check, off = charts.partly_seen(match["rallies"]), match["points"] - len(match["rallies"]), match["check"], charts.furthest_off(match, names)
st.caption("Metres are estimates and count rallies only, not the walking in between."
           + (f" In {hidden} of {len(match['rallies'])} rallies a player was partly out of the picture, so some of their running is missing." if hidden else "")
           + (f" {missing} {'point has' if missing == 1 else 'points have'} no labelled rally and {'is' if missing == 1 else 'are'} missing here." if missing else ""))

st.subheader("How far to trust it")
st.markdown(f"People also labelled {check['labelled_strokes']:,} shots in these rallies by hand. The computer found {check['found'] / check['labelled_strokes']:.0%} of them and gave "
            f"{check['named_right'] / check['found']:.0%} of those the same name. It never trained on any of the twelve matches, though six of them were used to choose its settings.")
st.markdown(f"Its shot shares are close to those labels, but not exact. The furthest off in this match is {off.who}'s {off.what}: {off.share:.0%} here, {off.by_hand:.0%} by hand. "
            "It also places whoever is at the far end of the court too far back, by about 0.75 m.")
st.markdown(f"The score, who won each rally, when it starts and ends, where the court's lines are and who plays on which side come from those "
            f"labels ([ShuttleSet]({SHUTTLESET})). Everything else on this page is the computer's own work. [How it works]({REPO}#readme).")
