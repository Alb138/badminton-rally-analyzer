"""Questions 5-6: how match winners win, and two players' profiles.

A player's points are their own winners plus their opponent's errors, so "match winners hit more winners"
is true by construction. Instead, each match's point margin is split into the part from winners and the
part from fewer errors.
"""
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from badminton_analyzer.analytics.resample import (
    Estimate, Stat, by_match, estimate, estimate_gap, paired_mean, ratio, ratio_diff,
)
from badminton_analyzer.analytics.tables import ERRORS, UNKNOWN
from badminton_analyzer.court import COURT_LENGTH_M, COURT_WIDTH_M, NET_Y_M, SHORT_SERVICE_FROM_NET_M
from badminton_analyzer.data.shuttleset import MERGED_CLASSES

POINT_SOURCES = ("won: own winner", "won: opponent error", "lost: own error", "lost: opponent winner")
RALLY_SHOTS = tuple(s for s in MERGED_CLASSES if s != "serve")
BACK_ZONE_M = 1.5  # the last 1.5 m inside the back boundary line
LANDING_ZONES = ("long", "back", "middle", "front", "own side")


def margin_split(rallies: pd.DataFrame, event: str = "MS") -> tuple[pd.DataFrame, dict[str, Estimate]]:
    """Per match, the winner's margin from winners and from fewer errors; and what that says overall.

    The estimates: `share` of the margin from errors; `baseline`, the share of all these rallies that end in an
    error, which is what the margin would show if errors mattered no more than their number; `excess`, share minus
    baseline; and `winners_gap` and `errors_gap`, the mean per match of each part.
    """
    r = rallies[(rallies.event == event) & rallies.ending.isin(("winner", *ERRORS))]
    winners, errors = r.ending == "winner", r.ending.isin(ERRORS)
    by_winner = r.ender == r.match_winner
    rows = []
    for match_id, part in r.groupby("match_id", sort=True):
        w, e, mine = winners.loc[part.index], errors.loc[part.index], by_winner.loc[part.index]
        row = {"match_id": match_id, "match_winner": part.match_winner.iloc[0], "match_loser": part.match_loser.iloc[0],
               "winner_winners": int((w & mine).sum()), "loser_winners": int((w & ~mine).sum()),
               "winner_errors": int((e & mine).sum()), "loser_errors": int((e & ~mine).sum())}
        row["from_winners"] = row["winner_winners"] - row["loser_winners"]
        row["from_errors"] = row["loser_errors"] - row["winner_errors"]
        row["margin"] = row["from_winners"] + row["from_errors"]
        rows.append(row)
    m, n = pd.DataFrame(rows), len(rows)
    if not n:
        return m, {k: estimate(ratio([], []), 0) for k in ("share", "baseline", "excess", "winners_gap", "errors_gap")}
    from_errors, margin = m.from_errors.to_numpy(float), m.margin.to_numpy(float)
    all_errors = (m.winner_errors + m.loser_errors).to_numpy(float)
    all_rallies = all_errors + (m.winner_winners + m.loser_winners).to_numpy(float)
    return m, {"share": estimate(ratio(from_errors, margin), n),
               "baseline": estimate(ratio(all_errors, all_rallies), n),
               "excess": estimate(ratio_diff(from_errors, margin, all_errors, all_rallies), n),
               "winners_gap": estimate(paired_mean(m.from_winners.to_numpy(float)), n),
               "errors_gap": estimate(paired_mean(from_errors), n)}


def final_margins(strokes: pd.DataFrame) -> pd.Series:
    """Per match, the winner's point margin in the final set scores (side A is the match winner)."""
    finals = strokes[strokes["last"]].groupby(["match_id", "set_id"]).tail(1)
    return (finals.score_a - finals.score_b).groupby(finals.match_id).sum()


def style_gaps(strokes: pd.DataFrame, event: str = "MS") -> pd.DataFrame:
    """Match winner (side A) minus loser (side B), per match, for measures that aren't outcomes.

    Serves are left out: the rally winner serves next, so match winners serve more, which would lower every
    other share of their shots.
    """
    s = strokes[(strokes.event == event) & (strokes.stroke > 1)]
    ids = sorted(s.match_id.unique())
    typed, every = s.shot != UNKNOWN, pd.Series(True, index=s.index)
    measures = {"smash_share": (s.shot == "smash", typed), "net_share": (s.shot == "net", typed),
                "backhand_share": (s.backhand.astype(bool), every)}
    rows = []
    for name, (hit, of) in measures.items():
        totals = {}
        for side in ("A", "B"):
            mine = s.side == side
            totals[side] = (by_match((hit & of & mine).astype(float), s.match_id, ids),
                            by_match((of & mine).astype(float), s.match_id, ids))
        (num_a, den_a), (num_b, den_b) = totals["A"], totals["B"]
        with np.errstate(divide="ignore", invalid="ignore"):
            per_match = num_a / den_a - num_b / den_b
        d = estimate(paired_mean(per_match), len(ids))
        rows.append({"measure": name, "winner": num_a.sum() / den_a.sum(), "loser": num_b.sum() / den_b.sum(),
                     "diff": d.value, "low": d.low, "high": d.high, "matches": len(ids)})
    return pd.DataFrame(rows)


def shared_opponents(matches: pd.DataFrame, a: str, b: str) -> list[str]:
    def opponents(p):
        return set(matches.loser[matches.winner == p]) | set(matches.winner[matches.loser == p])
    return sorted((opponents(a) & opponents(b)) - {a, b})


def _player_strokes(strokes: pd.DataFrame, player: str, opponents: Sequence[str] | None) -> pd.DataFrame:
    s = strokes[strokes.hitter == player]
    return s if opponents is None else s[s.opponent.isin(opponents)]


def _shot_rows(strokes: pd.DataFrame, player: str, opponents) -> tuple[pd.Series, pd.Series]:
    s = _player_strokes(strokes, player, opponents)
    s = s[(s.stroke > 1) & (s.shot != UNKNOWN)]
    return s.match_id, s.shot


def _source_rows(rallies: pd.DataFrame, player: str, opponents) -> tuple[pd.Series, pd.Series]:
    r = rallies[(rallies.match_winner == player) | (rallies.match_loser == player)]
    if opponents is not None:
        other = r.match_loser.where(r.match_winner == player, r.match_winner)
        r = r[other.isin(opponents)]
    r = r[r.ending.isin(("winner", *ERRORS))]
    won, by_winner = r.winner == player, r.ending == "winner"
    source = np.select([won & by_winner, won & ~by_winner, ~won & ~by_winner], POINT_SOURCES[:3], POINT_SOURCES[3])
    return r.match_id, pd.Series(source, index=r.index)


def _zone_rows(strokes: pd.DataFrame, player: str, opponents) -> tuple[pd.Series, pd.Series]:
    pts = landings(strokes, player, opponents)
    edges = [-np.inf, 0, BACK_ZONE_M, NET_Y_M - SHORT_SERVICE_FROM_NET_M, NET_Y_M, np.inf]
    return pts.match_id, pd.cut(pts.y, edges, labels=LANDING_ZONES, right=False).astype(str)


Rows = Callable[[pd.DataFrame, str, Sequence[str] | None], tuple[pd.Series, pd.Series]]
# What a profile splits by: how to read a player's rows, the categories in order, and what each row counts.
_PROFILES: dict[str, tuple[Rows, Sequence[str], str]] = {
    "shot": (_shot_rows, RALLY_SHOTS, "strokes"),
    "source": (_source_rows, POINT_SOURCES, "rallies"),
    "zone": (_zone_rows, LANDING_ZONES, "landings"),
}


def _totals(match: pd.Series, category: pd.Series, value: str, ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per match: rows in the category, and all rows."""
    return by_match((category == value).astype(float), match, ids), by_match(pd.Series(1.0, index=match.index), match, ids)


def _category_share(match: pd.Series, category: pd.Series, value: str) -> tuple[Stat, int]:
    ids = sorted(match.unique())
    return ratio(*_totals(match, category, value, ids)), len(ids)


def _profile(kind: str, data: pd.DataFrame, players: Sequence[str], opponents: Sequence[str] | None) -> pd.DataFrame:
    read, order, count = _PROFILES[kind]
    rows = []
    for player in players:
        match, category = read(data, player, opponents)
        for value in order if len(match) else ():
            e = estimate(*_category_share(match, category, value))
            rows.append({"player": player, kind: value, "share": e.value, "low": e.low, "high": e.high,
                         count: len(match)})
    return pd.DataFrame(rows, columns=["player", kind, "share", "low", "high", count])


def shot_mix(strokes: pd.DataFrame, players: Sequence[str], opponents: Sequence[str] | None = None) -> pd.DataFrame:
    """Each player's share of each shot type after the serve, resampling that player's own matches."""
    return _profile("shot", strokes, players, opponents)


def point_sources(rallies: pd.DataFrame, players: Sequence[str], opponents: Sequence[str] | None = None
                  ) -> pd.DataFrame:
    """How each player's rallies end: won by their winner or the opponent's error, lost by the reverse."""
    return _profile("source", rallies, players, opponents)


def landing_zones(strokes: pd.DataFrame, players: Sequence[str], opponents: Sequence[str] | None = None
                  ) -> pd.DataFrame:
    """Each player's share of landings per zone: long, the last 1.5 m, the middle, the front, or their own side."""
    return _profile("zone", strokes, players, opponents)


def profile_gaps(kind: str, data: pd.DataFrame, players: tuple[str, str], opponents: Sequence[str] | None = None
                 ) -> pd.DataFrame:
    """First player minus second, per category of a profile ("shot", "source" or "zone").

    The two players' matches are resampled separately, or all together when they share some by having met.
    """
    read, order, _ = _PROFILES[kind]
    first, second = (read(data, p, opponents) for p in players)
    met = set(first[0]) & set(second[0])
    every = sorted(set(first[0]) | set(second[0]))
    rows = []
    for value in order:
        if met:
            e = estimate(ratio_diff(*_totals(*first, value, every), *_totals(*second, value, every)), len(every))
        else:
            e = estimate_gap(*_category_share(*first, value), *_category_share(*second, value))
        rows.append({kind: value, "diff": e.value, "low": e.low, "high": e.high})
    return pd.DataFrame(rows, columns=[kind, "diff", "low", "high"])


def landings(strokes: pd.DataFrame, player: str, opponents: Sequence[str] | None = None) -> pd.DataFrame:
    """Where the player's shots land (serves left out), seen from the hitter's side: landings in the far half."""
    s = _player_strokes(strokes, player, opponents)
    s = s[(s.stroke > 1) & s.land_x.notna() & s.land_y.notna()]
    near = s.hitter_y.gt(NET_Y_M).where(s.hitter_y.notna(), s.land_y.lt(NET_Y_M))
    x = s.land_x.where(near, COURT_WIDTH_M - s.land_x)
    y = s.land_y.where(near, COURT_LENGTH_M - s.land_y)
    return pd.DataFrame({"match_id": s.match_id.to_numpy(), "x": x.to_numpy(float), "y": y.to_numpy(float)})
