"""Match explorer: how professional singles players play, from ShuttleSet's hand labels.

Run it from the repo's root: uv run streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # on Streamlit's servers the project itself isn't installed

import views  # noqa: E402

from badminton_analyzer.analytics.players import (  # noqa: E402
    landing_zones, landings, point_sources, profile_gaps, shot_mix,
)
from badminton_analyzer.analytics.style import EVENT_NAMES  # noqa: E402

REPO = "https://github.com/Alb138/badminton-rally-analyzer"
ANALYSIS = f"{REPO}/blob/main/docs/results/shuttleset_analysis.md"
VIDEO_DEMO = "https://huggingface.co/spaces/Alb138/badminton-rally-analyzer"
SHUTTLESET = "https://github.com/wywyWang/CoachAI-Projects"
CHARTS = ROOT / "docs" / "results" / "shuttleset_analysis"
# From docs/results/shuttleset_analysis.md, which has the intervals and the limits.
FINDINGS = (
    ("Most rallies end in an error, not a winner", "endings.png",
     "About a third of rallies end in an outright winner (34% in men's singles, 33% in women's). Nearly all the others go "
     "out, into the net or short of it."),
    ("Smashes win more rallies than they lose", "risk_reward.png",
     "In men's singles, 13.8% of smashes win the rally outright and 7.9% lose it by the hitter's error. Push and rush shots "
     "also come out ahead. Every other shot loses more rallies than it wins."),
    ("Serving gives no clear edge", "serve.png",
     "The server won 49.9% of men's rallies and 48.4% of women's. Both are within chance of an even split."),
    ("Matches are won on the loser's errors", "margin.png",
     "In men's singles, match winners gained 7.7 rallies per match from the loser making more errors, and no clear number "
     "from hitting more winners. Still, in 14 of 33 matches the loser hit more winners."),
)
PROFILES = (("shot", "Shots they play", "Share of their shots after the serve."),
            ("source", "How their rallies end", "Share of their rallies that ended in a winner or an error."),
            ("zone", "How deep their shots land", "Share of their landings, serves left out."))

st.set_page_config(page_title="Badminton match explorer", page_icon="🏸", layout="wide")


@st.cache_data
def data() -> views.Data:
    return views.load(Path(__file__).parent / "data")


@st.cache_data
def profile(kind: str, who: tuple[str, ...]) -> pd.DataFrame:
    d = data()
    read = {"shot": shot_mix, "source": point_sources, "zone": landing_zones}[kind]
    return read(d.rallies if kind == "source" else d.strokes, who)


@st.cache_data
def gaps(kind: str, who: tuple[str, str]) -> pd.DataFrame:
    d = data()
    return profile_gaps(kind, d.rallies if kind == "source" else d.strokes, who)


def matches_text(n: int) -> str:
    return f"{n} match" if n == 1 else f"{n} matches"


def pick_player(label: str, counts: dict[str, int], key: str) -> str:
    by_label = {f"{views.name(p)} ({matches_text(n)})": p for p, n in counts.items()}
    return by_label[st.selectbox(label, list(by_label), key=key)]


def of_player(matches: pd.DataFrame, player: str) -> pd.DataFrame:
    return matches[(matches.winner == player) | (matches.loser == player)]


def player_tab(player: str, n: int) -> None:
    mine = of_player(data().matches, player)
    st.subheader(views.name(player))
    st.markdown(f"{matches_text(n)} in this data, {int((mine.winner == player).sum())} won.")
    if n < views.MIN_MATCHES:
        st.info(f"Only {matches_text(n)}: this describes {'that match' if n == 1 else 'those matches'}, not how "
                f"{views.name(player)} usually plays.")
    points = landings(data().strokes, player)
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("**Where their shots land**")
        st.caption("The opponent's half: back line at the top, net at the bottom. Darker means more shots landed there.")
        st.altair_chart(views.landing_map(points), width="content")
    with right:
        for kind, title, note in PROFILES[:2]:
            st.markdown(f"**{title}**")
            st.caption(note)
            st.altair_chart(views.share_bars(profile(kind, (player,)), kind), width="stretch")


def compare_tab(player: str, counts: dict[str, int]) -> None:
    other = pick_player("Compare with", {p: n for p, n in counts.items() if p != player}, "other")
    who, names, n = (player, other), (views.name(player), views.name(other)), (counts[player], counts[other])
    met = len(of_player(of_player(data().matches, player), other))
    st.markdown(f"{names[0]}: {matches_text(n[0])}. {names[1]}: {matches_text(n[1])}."
                + (f" They met {'once' if met == 1 else f'{met} times'} in this data." if met else ""))
    if min(n) < views.MIN_MATCHES:
        st.info(f"Fewer than {views.MIN_MATCHES} matches for at least one of them, so no difference is called clear.")
    points = [landings(data().strokes, p) for p in who]
    cells = [views.landing_cells(p) for p in points]
    most = max((float(c.share.max()) for c in cells if len(c)), default=None)
    st.markdown("**Where their shots land**")
    st.caption("The opponent's half: back line at the top, net at the bottom. Both maps use the same scale.")
    for column, title, pts in zip(st.columns(2, gap="large"), names, points):
        with column:
            st.markdown(title)
            st.altair_chart(views.landing_map(pts, most), width="content")
    for kind, title, note in PROFILES:
        st.markdown(f"**{title}**")
        st.caption(note)
        left, right = st.columns([3, 2], gap="large")
        left.altair_chart(views.share_bars(profile(kind, who), kind), width="stretch")
        right.dataframe(views.verdicts(gaps(kind, who), kind, names, n), hide_index=True, width="stretch")
    st.caption(f"Differences are {names[0]} minus {names[1]}, in percentage points. One is called clear when its 95% interval, from "
               "resampling whole matches, leaves out zero. With this many comparisons, a few will look clear by chance.")


def match_tab(player: str) -> None:
    mine = of_player(data().matches, player)
    titles = {views.match_title(m): m for m in mine.itertuples()}
    m = titles[st.selectbox("Match", list(titles), key="match")]
    rallies = data().rallies[data().rallies.match_id == m.match_id]
    st.markdown(f"**{m.score.replace('*', chr(92) + '*')}**")
    if "*" in m.score:
        st.caption("\\* The labels stop before this set's last point, so the real final score is higher.")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**The score, rally by rally**")
        for chart in views.score_charts(rallies, m.winner, m.loser):
            st.altair_chart(chart, width="stretch")
    with right:
        st.markdown("**Winners and errors**")
        st.caption("Rallies each player ended with a winner, or lost by hitting out, into the net or short of it.")
        st.altair_chart(views.tally_chart(rallies, m.winner, m.loser), width="stretch")
        unknown = int((~rallies.ending.isin(("winner", *views.ERRORS))).sum())
        if unknown:
            st.caption(f"{unknown} of the {len(rallies)} labelled rallies have no usable ending and aren't counted here.")


def findings_tab() -> None:
    st.markdown(f"What all 44 matches say together. The [full analysis]({ANALYSIS}) has the method, the intervals and the limits.")
    for title, picture, words in FINDINGS:
        st.subheader(title)
        st.markdown(words)
        st.image(CHARTS / picture, width=720)


st.title("Badminton match explorer")
st.markdown(f"How 27 professional singles players play: 44 matches from 2018 to 2021, 36,483 shots, each labelled by hand in "
            f"[ShuttleSet]({SHUTTLESET}). Part of the [badminton rally analyzer]({REPO}), which can also "
            f"[analyze a video of a rally]({VIDEO_DEMO}).")
first, second = st.columns([1, 2])
with first:
    event = st.radio("Event", list(EVENT_NAMES.values()), horizontal=True, key="event")
counts = views.players(data().matches, next(k for k, v in EVENT_NAMES.items() if v == event))
with second:
    player = pick_player("Player", counts, "player")

tabs = st.tabs(["Player", "Compare two players", "One match", "Main findings"])
with tabs[0]:
    player_tab(player, counts[player])
with tabs[1]:
    compare_tab(player, counts)
with tabs[2]:
    match_tab(player)
with tabs[3]:
    findings_tab()

st.divider()
st.caption("An \"error\" here is any shot that went out, into the net or short of it. The labels don't say whether a good attack "
           "forced it, so it doesn't mean an unforced error. The matches were picked by ShuttleSet's authors and don't cover "
           "every match these players played.")
