"""The match explorer's charts and texts, from the tables in dashboard/data. No Streamlit here."""
from dataclasses import dataclass
from html import escape
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd

from badminton_analyzer.analytics.players import LANDING_ZONES, POINT_SOURCES, RALLY_SHOTS, profile_gaps
from badminton_analyzer.analytics.style import (
    DENSITY_STEPS, DOUBLES_LONG_SERVICE_M, ENDING_NAMES, GRID, PLAYER_COLOURS, SHOT_NAMES, TEXT, TEXT_2,
)
from badminton_analyzer.analytics.tables import ERRORS
from badminton_analyzer.court import COURT_WIDTH_M, NET_Y_M, SHORT_SERVICE_FROM_NET_M, SINGLES_WIDTH_M

MIN_MATCHES = 5  # below this, resampling matches says little about how sure a number is
CELL_M = 0.5
PIXELS_PER_M = 45  # the map then fits a 360-pixel-wide phone
MAP_X, MAP_Y = (-0.5, COURT_WIDTH_M + 0.4), (-1.5, NET_Y_M + 0.3)  # with room for landings that are out
LABELS = {
    "shot": {s: SHOT_NAMES[s] for s in RALLY_SHOTS},
    "source": dict(zip(POINT_SOURCES, ("won: own winner", "won: opponent's error", "lost: own error", "lost: opponent's winner"))),
    "zone": dict(zip(LANDING_ZONES, ("past the back line", "last 1.5 m", "middle", "front, by the net", "own side of the net"))),
}

INTRO = "How 27 professional singles players play: 44 matches from 2018 to 2021, 36,483 shots, each labelled by hand in"
# Title, picture and text; docs/results/shuttleset_analysis.md has the same numbers with their intervals and limits.
FINDINGS = (
    ("Most rallies end in an error, not a winner", "endings.png",
     "Only 34.3% of men's rallies and 32.7% of women's end in an outright winner. Nearly all the others go out, into the net "
     "or short of it."),
    ("Smashes win more rallies than they lose", "risk_reward.png",
     "In men's singles, 13.8% of smashes win the rally outright and 7.9% lose it by the hitter's error. Push and rush shots "
     "also come out ahead. Every other shot loses more rallies than it wins."),
    ("Serving gives no clear edge", "serve.png",
     "The server won 49.9% of men's rallies and 48.4% of women's. Both are within chance of an even split."),
    ("Most of a match winner's margin comes from the loser's errors", "margin.png",
     "In men's singles, match winners gained 7.7 rallies per match from the loser making more errors, and no clear number "
     "from hitting more winners. In 14 of 33 matches the loser even hit more winners. But most rallies end in an error "
     "anyway, so this doesn't show that errors matter more than their number."),
)


@dataclass(frozen=True)
class Data:
    strokes: pd.DataFrame
    rallies: pd.DataFrame
    matches: pd.DataFrame


def load(folder: Path) -> Data:
    folder = Path(folder)
    return Data(pd.read_parquet(folder / "strokes.parquet"), pd.read_parquet(folder / "rallies.parquet"),
                pd.read_csv(folder / "matches.csv"))


def name(player: str) -> str:
    """ShuttleSet writes family names in capitals: "Viktor AXELSEN" becomes "Viktor Axelsen"."""
    return " ".join(w.capitalize() if w.isupper() and len(w.strip(".")) > 1 else w for w in player.split())


def players(matches: pd.DataFrame, event: str) -> dict[str, int]:
    """The event's players and how many matches each has, most first."""
    m = matches[matches.event == event]
    counts = pd.concat([m.winner, m.loser]).value_counts()
    return {p: int(n) for p, n in sorted(counts.items(), key=lambda item: (-item[1], name(item[0])))}


def match_title(m) -> str:
    day = pd.Timestamp(m.date)
    return f"{name(m.winner)} beat {name(m.loser)}, {m.tournament} {m.round} ({day.day} {day:%b %Y})"


def gaps(kind: str, data: Data, who: tuple[str, str]) -> pd.DataFrame:
    """The first player's shares minus the second's. The resampling always takes the two in one order, the analysis
    page's for its own pair, so swapping them only flips the signs."""
    fixed = tuple(sorted(who, reverse=True))
    out = profile_gaps(kind, data.rallies if kind == "source" else data.strokes, fixed)
    return out if fixed == who else out.assign(diff=-out["diff"], low=-out["high"], high=-out["low"])


def verdicts(gaps: pd.DataFrame, kind: str, names: tuple[str, str], n_matches: tuple[int, int]) -> pd.DataFrame:
    """Each difference between two players in plain words; "clear" needs enough matches of both."""
    few = min(n_matches) < MIN_MATCHES

    def row(g) -> dict:
        if np.isnan(g.diff_):
            verdict = "No data"
        elif few:
            verdict = "Too few matches"
        else:
            verdict = f"{names[0]} more" if g.low > 0 else f"{names[1]} more" if g.high < 0 else "No clear difference"
        known = not np.isnan(g.diff_)
        return {"What": LABELS[kind][g.key], "Verdict": verdict, "Points": f"{100 * g.diff_:+.1f}" if known else "–",
                "95% interval": f"{100 * g.low:+.1f} to {100 * g.high:+.1f}" if known and not few else "–"}

    renamed = gaps.rename(columns={kind: "key", "diff": "diff_"})  # "diff" is also a pandas method
    return pd.DataFrame([row(g) for g in renamed.itertuples()])


def legend(names: tuple[str, ...], colours: tuple[str, ...] = PLAYER_COLOURS) -> str:
    """Both players' colours as page text: inside a chart, long names don't fit on a phone."""
    entry = '<span style="margin-right:1.2em; white-space:nowrap"><span style="color:{}">&#9632;</span> {}</span>'
    return f'<div style="font-size:0.9rem">{" ".join(entry.format(c, escape(n)) for c, n in zip(colours, names))}</div>'


def landing_cells(points: pd.DataFrame) -> pd.DataFrame:
    """Share of the landings in each half-metre cell; x and y are the cell's far-left corner."""
    if points.empty:
        return pd.DataFrame(columns=["x", "y", "x2", "y2", "share"])
    cells = pd.DataFrame({"x": np.floor(points.x / CELL_M) * CELL_M, "y": np.floor(points.y / CELL_M) * CELL_M})
    out = cells.value_counts(normalize=True).rename("share").reset_index()
    return out.assign(x2=out.x + CELL_M, y2=out.y + CELL_M)


def _court_lines() -> pd.DataFrame:
    side, short = (COURT_WIDTH_M - SINGLES_WIDTH_M) / 2, NET_Y_M - SHORT_SERVICE_FROM_NET_M
    across = [(0, y, COURT_WIDTH_M, y) for y in (0, DOUBLES_LONG_SERVICE_M, short)]
    along = [(x, 0, x, NET_Y_M) for x in (0, side, COURT_WIDTH_M - side, COURT_WIDTH_M)]
    middle = [(COURT_WIDTH_M / 2, 0, COURT_WIDTH_M / 2, short)]
    return pd.DataFrame(across + along + middle, columns=["x", "y", "x2", "y2"])


def landing_map(points: pd.DataFrame, most: float | None = None, steps=DENSITY_STEPS, net_on_top: bool = False,
                what: str = "landings") -> alt.LayerChart:
    """Half a court: back line at the top, net at the bottom, or the other way round. ``most`` sets the darkest share, to
    compare maps."""
    cells = landing_cells(points)
    top = most or max(float(cells.share.max()) if len(cells) else 0, 1e-9)
    x = alt.X("x:Q", scale=alt.Scale(domain=MAP_X, nice=False), axis=None)
    y = alt.Y("y:Q", scale=alt.Scale(domain=MAP_Y, nice=False, reverse=not net_on_top), axis=None)
    heat = alt.Chart(cells).mark_rect(clip=True).encode(
        x=x, x2="x2", y=y, y2="y2", tooltip=[alt.Tooltip("share:Q", title=f"Share of {what}", format=".1%")],
        color=alt.Color("share:Q", scale=alt.Scale(domain=[0, top], range=list(steps), interpolate="rgb"), legend=None))
    lines = alt.Chart(_court_lines()).mark_rule(color=TEXT_2, strokeWidth=1).encode(x=x, y=y, x2="x2", y2="y2")
    net = alt.Chart(pd.DataFrame({"x": [-0.2], "x2": [COURT_WIDTH_M + 0.2], "y": [NET_Y_M]})).mark_rule(
        color=TEXT, strokeWidth=4).encode(x=x, x2="x2", y=y)
    # A metre is equally long both ways.
    width, height = (round(PIXELS_PER_M * (high - low)) for low, high in (MAP_X, MAP_Y))
    return alt.layer(heat, lines, net).properties(width=width, height=height)


def share_bars(profile: pd.DataFrame, kind: str) -> alt.LayerChart:
    """Shares per category: one bar each, or one per player next to each other."""
    who = list(dict.fromkeys(profile.player))
    df = profile.assign(what=profile[kind].map(LABELS[kind]), who=profile.player.map(name))
    return _bars(df, "share", list(LABELS[kind].values()), [name(p) for p in who], ".0%", "Share")


def _bars(df: pd.DataFrame, value: str, order: list[str], names: list[str], fmt: str, title: str,
          colours: tuple[str, ...] = PLAYER_COLOURS) -> alt.LayerChart:
    several = len(names) > 1
    y = alt.Y("what:N", sort=order, title=None, axis=alt.Axis(labelLimit=200, ticks=False, domain=False, labelPadding=8))
    offset = {"yOffset": alt.YOffset("who:N", sort=names)} if several else {}
    room = 1.15 * max(float(df[value].max()) if len(df) else 0, 1e-9)  # for the numbers at the bars' ends
    x = alt.X(f"{value}:Q", scale=alt.Scale(domain=[0, room], nice=False), title=None, axis=None)
    tips = [alt.Tooltip("who:N", title="Player"), alt.Tooltip("what:N", title="What"), alt.Tooltip(f"{value}:Q", title=title, format=fmt)]
    base = alt.Chart(df).encode(y=y, x=x, tooltip=tips, **offset)
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=alt.Color(
        "who:N", scale=alt.Scale(domain=names or [""], range=list(colours[:max(len(names), 1)])), legend=None))
    text = base.mark_text(align="left", dx=4, color=TEXT).encode(text=alt.Text(f"{value}:Q", format=fmt))
    return alt.layer(bars, text).properties(height=max(len(order), 1) * (46 if several else 34))


def winners_and_errors(rallies: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """How often each player ended a rally with a winner or an error, in one match."""
    rows = [{"player": p, "what": ENDING_NAMES[e], "count": int(((rallies.ender == p) & (rallies.ending == e)).sum())}
            for p in (a, b) for e in ("winner", *ERRORS)]
    return pd.DataFrame(rows)


def tally_chart(rallies: pd.DataFrame, a: str, b: str) -> alt.LayerChart:
    df = winners_and_errors(rallies, a, b)
    order = [ENDING_NAMES[e] for e in ("winner", *ERRORS)]
    return _bars(df.assign(who=df.player.map(name)), "count", order, [name(a), name(b)], "d", "Rallies")


def score_lines(rallies: pd.DataFrame, winner: str, loser: str) -> pd.DataFrame:
    """Both players' scores after each labelled rally of each set, from 0-0."""
    rows = []
    for number, (_, part) in enumerate(rallies.sort_values("rally").groupby("set_id", sort=True), start=1):
        for player, column in ((winner, "score_a"), (loser, "score_b")):
            scores = [0, *part[column]]
            rows += [{"set": f"Set {number}", "player": player, "rally": i, "score": int(s)} for i, s in enumerate(scores)]
    return pd.DataFrame(rows)


def missing_points(rallies: pd.DataFrame) -> int:
    """Points in one match with no labelled rally: the score then goes up by more than one."""
    total = rallies.sort_values("rally").eval("score_a + score_b")
    return int((total.groupby(rallies.set_id).diff().fillna(total) - 1).clip(lower=0).sum())


def score_charts(rallies: pd.DataFrame, winner: str, loser: str, who: tuple[str, str]) -> dict[str, alt.Chart]:
    """One chart per set, all on the same score scale. ``who`` orders the two players' colours."""
    df = score_lines(rallies, winner, loser)
    df["who"], names = df.player.map(name), [name(p) for p in who]
    top = int(df.score.max())
    charts = {}
    for label, part in df.groupby("set", sort=False):
        charts[label] = alt.Chart(part).mark_line(
            interpolate="step-after", strokeWidth=2).encode(
            x=alt.X("rally:Q", title="Rallies played", axis=alt.Axis(grid=False, tickMinStep=5)),
            y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, top]), axis=alt.Axis(gridColor=GRID, tickCount=4)),
            color=alt.Color("who:N", scale=alt.Scale(domain=names, range=list(PLAYER_COLOURS)), legend=None),
            tooltip=[alt.Tooltip("who:N", title="Player"), alt.Tooltip("rally:Q", title="Rally"), alt.Tooltip("score:Q", title="Score")],
        ).properties(height=210)
    return charts
