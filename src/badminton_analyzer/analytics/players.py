"""Questions 5-6: how match winners win, and two players' profiles.

A player's points are their own winners plus their opponent's errors, so "match winners hit more winners"
is true by construction. Instead, each match's point margin is split into the part from winners and the
part from fewer errors.
"""
from collections.abc import Sequence

import numpy as np
import pandas as pd

from badminton_analyzer.analytics.resample import Estimate, by_match, estimate, paired_mean, ratio
from badminton_analyzer.analytics.tables import ERRORS, UNKNOWN
from badminton_analyzer.court import COURT_LENGTH_M, COURT_WIDTH_M, NET_Y_M
from badminton_analyzer.data.shuttleset import MERGED_CLASSES

POINT_SOURCES = ("won: own winner", "won: opponent error", "lost: own error", "lost: opponent winner")
SHOT_MIX_COLUMNS = ["player", "shot", "share", "low", "high", "strokes"]


def margin_split(rallies: pd.DataFrame, event: str = "MS") -> tuple[pd.DataFrame, Estimate]:
    """Per match, the winner's margin from winners and from fewer errors; and the share from errors overall."""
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
    per_match = pd.DataFrame(rows)
    if per_match.empty:
        return per_match, estimate(ratio(np.array([]), np.array([])), 0)
    share = estimate(ratio(per_match.from_errors.to_numpy(float), per_match.margin.to_numpy(float)), len(per_match))
    return per_match, share


def style_gaps(strokes: pd.DataFrame, event: str = "MS") -> pd.DataFrame:
    """Match winner (side A) minus loser (side B), per match, for measures that aren't outcomes."""
    s = strokes[strokes.event == event]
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


def shot_mix(strokes: pd.DataFrame, players: Sequence[str], opponents: Sequence[str] | None = None) -> pd.DataFrame:
    """Each player's share of each shot type, resampling that player's own matches."""
    rows = []
    for player in players:
        s = _player_strokes(strokes, player, opponents)
        s = s[s.shot != UNKNOWN]
        ids = sorted(s.match_id.unique())
        den = by_match(pd.Series(1.0, index=s.index), s.match_id, ids)
        for shot in MERGED_CLASSES:
            if not len(s):
                break
            e = estimate(ratio(by_match((s.shot == shot).astype(float), s.match_id, ids), den), len(ids))
            rows.append({"player": player, "shot": shot, "share": e.value, "low": e.low, "high": e.high,
                         "strokes": len(s)})
    return pd.DataFrame(rows, columns=SHOT_MIX_COLUMNS)


def point_sources(rallies: pd.DataFrame, players: Sequence[str], opponents: Sequence[str] | None = None
                  ) -> pd.DataFrame:
    """How each player's rallies end: won by their winner or the opponent's error, lost by the reverse."""
    rows = []
    for player in players:
        r = rallies[(rallies.match_winner == player) | (rallies.match_loser == player)]
        if opponents is not None:
            other = np.where(r.match_winner == player, r.match_loser, r.match_winner)
            r = r[pd.Series(other, index=r.index).isin(opponents)]
        r = r[r.ending.isin(("winner", *ERRORS))]
        won, by_winner = r.winner == player, r.ending == "winner"
        sources = (won & by_winner, won & ~by_winner, ~won & ~by_winner, ~won & by_winner)
        ids = sorted(r.match_id.unique())
        den = by_match(pd.Series(1.0, index=r.index), r.match_id, ids)
        for name, mask in zip(POINT_SOURCES, sources):
            e = estimate(ratio(by_match(mask.astype(float), r.match_id, ids), den), len(ids))
            rows.append({"player": player, "source": name, "share": e.value, "low": e.low, "high": e.high,
                         "rallies": len(r)})
    return pd.DataFrame(rows, columns=["player", "source", "share", "low", "high", "rallies"])


def landings(strokes: pd.DataFrame, player: str, opponents: Sequence[str] | None = None) -> pd.DataFrame:
    """Where the player's shots land (serves left out), seen from the hitter's side: landings in the far half."""
    s = _player_strokes(strokes, player, opponents)
    s = s[(s.stroke > 1) & s.land_x.notna() & s.land_y.notna()]
    near = s.hitter_y.gt(NET_Y_M).where(s.hitter_y.notna(), s.land_y.lt(NET_Y_M))
    x = s.land_x.where(near, COURT_WIDTH_M - s.land_x)
    y = s.land_y.where(near, COURT_LENGTH_M - s.land_y)
    return pd.DataFrame({"x": x.to_numpy(float), "y": y.to_numpy(float)})
