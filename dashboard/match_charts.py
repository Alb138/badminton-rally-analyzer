"""The full-match page's tables and charts, from one file of dashboard/static/matches. No Streamlit here."""
import json
from collections import Counter
from pathlib import Path

import altair as alt
import pandas as pd

import views
from badminton_analyzer.analytics.players import RALLY_SHOTS
from badminton_analyzer.analytics.style import SHOT_NAMES, SURFACE
from badminton_analyzer.court import COURT_LENGTH_M, COURT_WIDTH_M

CM = 100
SHOTS = [SHOT_NAMES[s] for s in RALLY_SHOTS]
COLOURS = ("#1f7fc4", "#d96a0b")  # the match winner and the loser; lighter shades of both on the drawn court
SHADES = ((SURFACE, "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"), (SURFACE, "#fde0d0", "#f9b48f", "#f0762f", "#b84a12", "#742b06"))
PARTLY_SEEN = 0.9  # as in the rally report


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def of_game(match: dict, game: int | None) -> list[dict]:
    return [r for r in match["rallies"] if game in (None, r["game"])]


def standing(rallies: list[dict], who: int) -> pd.DataFrame:
    """Where a player was, ten times a second, on their own half: x from their left, y from the back line to the net."""
    rows = []
    for r in rallies:
        near = r["near"] == "ab"[who]
        for p in r["paths"][who]:
            if p:
                x, y = p[0] / CM, p[1] / CM
                rows.append((x, COURT_LENGTH_M - y) if near else (COURT_WIDTH_M - x, y))
    return pd.DataFrame(rows, columns=["x", "y"])


def _shares(counts: list[dict[str, int]], names: tuple[str, str]) -> pd.DataFrame:
    """Each player's shots after the serve, as shares by type."""
    rows = []
    for player, count in zip(names, counts):
        total = max(sum(count.get(what, 0) for what in SHOTS), 1)
        rows += [{"who": player, "what": what, "share": count.get(what, 0) / total} for what in SHOTS]
    return pd.DataFrame(rows)


def shot_shares(rallies: list[dict], names: tuple[str, str]) -> pd.DataFrame:
    return _shares([Counter(s["name"] for r in rallies for s in r["shots"] if s["by"] == who) for who in (0, 1)], names)


def furthest_off(match: dict, names: tuple[str, str]):
    """The shot share that differs most from the hand labels, over the rallies of this match: who, what, share, by_hand."""
    df = shot_shares(match["rallies"], names).assign(by_hand=_shares(match["check"]["by_hand"], names).share)
    return df.loc[(df.share - df.by_hand).abs().idxmax()]


def shot_chart(rallies: list[dict], names: tuple[str, str]) -> alt.LayerChart:
    return views._bars(shot_shares(rallies, names), "share", SHOTS, list(names), ".0%", "Share", COLOURS)


def standing_maps(rallies: list[dict]) -> list[alt.LayerChart]:
    points = [standing(rallies, who) for who in (0, 1)]
    cells = [views.landing_cells(p) for p in points]
    most = max((float(c.share.max()) for c in cells if len(c)), default=None)
    return [views.landing_map(p, most, steps, net_on_top=True, what="their time") for p, steps in zip(points, SHADES)]


def game_table(match: dict, names: tuple[str, str]) -> pd.DataFrame:
    """One line per game and one for the match."""
    def line(label: str, score: str, rallies: list[dict]) -> dict:
        n = max(len(rallies), 1)
        return {"": label, "Score": score, **{f"{name} ran": f"{sum(r['metres'][k] for r in rallies):,.0f} m" for k, name in enumerate(names)},
                "Rallies": str(len(rallies)), "Shots per rally": f"{sum(len(r['shots']) for r in rallies) / n:.1f}"}
    games = sorted({r["game"] for r in match["rallies"]})
    return pd.DataFrame([line(f"Game {g}", match["games"][g - 1].replace("*", ""), of_game(match, g)) for g in games]
                        + [line("Match", "", match["rallies"])])


def partly_seen(rallies: list[dict]) -> int:
    return sum(min(r["seen"]) < PARTLY_SEEN for r in rallies)
