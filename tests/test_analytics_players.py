import math

import numpy as np
import pandas as pd
import pytest

from badminton_analyzer.analytics.players import (
    landings, margin_split, point_sources, shared_opponents, shot_mix, style_gaps,
)
from tests.analytics_data import rally_rows


def test_margin_split_attributes_the_margin_to_winners_and_errors():
    # (ending, ender, rally winner): P1 hits 5 winners and makes 2 errors; P2 hits 3 winners and makes 6 errors.
    plan = ([("winner", "P1", "P1")] * 5 + [("winner", "P2", "P2")] * 3 + [("out", "P1", "P2")] * 2
            + [("net", "P2", "P1")] * 6 + [("unknown", "P1", "P1"), ("other", "P2", "P1")])
    r = rally_rows(ending=[p[0] for p in plan], ender=[p[1] for p in plan], winner=[p[2] for p in plan])
    per_match, share = margin_split(r)
    row = per_match.set_index("match_id").loc["M1"]
    assert row[["winner_winners", "loser_winners", "winner_errors", "loser_errors"]].tolist() == [5, 3, 2, 6]
    assert row[["from_winners", "from_errors", "margin"]].tolist() == [2, 4, 6]
    assert share.value == pytest.approx(4 / 6)


def strokes_frame(rows) -> pd.DataFrame:
    cols = ["match_id", "event", "side", "hitter", "opponent", "stroke", "shot", "backhand", "hitter_y", "land_x",
            "land_y"]
    return pd.DataFrame(rows, columns=cols)


def two_sided_match(match_id):
    a = [("smash", True), ("smash", False), ("net", False), ("clear", False)]
    b = [("net", True), ("net", True), ("lob", False), ("unknown", False)]
    return ([(match_id, "MS", "A", "P1", "P2", 2, s, bh, np.nan, np.nan, np.nan) for s, bh in a]
            + [(match_id, "MS", "B", "P2", "P1", 2, s, bh, np.nan, np.nan, np.nan) for s, bh in b])


def test_style_gaps_are_winner_minus_loser_per_match():
    t = style_gaps(strokes_frame(two_sided_match("M1") + two_sided_match("M2"))).set_index("measure")
    assert t.loc["smash_share", ["winner", "loser", "diff"]].tolist() == pytest.approx([0.5, 0.0, 0.5])
    assert t.loc["net_share", ["winner", "loser", "diff"]].tolist() == pytest.approx([0.25, 2 / 3, 0.25 - 2 / 3])
    assert t.loc["backhand_share", ["winner", "loser", "diff"]].tolist() == pytest.approx([0.25, 0.5, -0.25])
    assert (t.matches == 2).all()


def test_shared_opponents_leaves_out_the_two_players():
    m = pd.DataFrame({"winner": ["X", "X", "P", "Y", "X"], "loser": ["P", "Q", "Y", "R", "Y"]})
    assert shared_opponents(m, "X", "Y") == ["P"]


MIX = [("M1", "MS", "A", "X", "P", 2, s, False, np.nan, np.nan, np.nan) for s in ["smash", "smash", "net", "unknown"]]
MIX += [("M2", "MS", "A", "X", "Q", 2, s, False, np.nan, np.nan, np.nan) for s in ["net", "net"]]


def test_shot_mix_resamples_within_each_players_matches_and_filters_opponents():
    every = shot_mix(strokes_frame(MIX), ["X"]).set_index("shot")
    assert every.loc["smash", "share"] == pytest.approx(2 / 5)
    assert every.loc["net", "share"] == pytest.approx(3 / 5)
    assert (every.strokes == 5).all()
    assert every.loc["smash", "low"] < every.loc["smash", "high"]  # the two matches differ
    vs_p = shot_mix(strokes_frame(MIX), ["X"], opponents=["P"]).set_index("shot")
    assert vs_p.loc["smash", "share"] == pytest.approx(2 / 3)
    assert (vs_p.strokes == 3).all()


def test_shot_mix_with_no_matching_matches_is_empty():
    t = shot_mix(strokes_frame(MIX), ["X"], opponents=["Z"])
    assert t.empty
    assert list(t.columns) == ["player", "shot", "share", "low", "high", "strokes"]


def test_point_sources_sum_to_one_per_player():
    r = rally_rows(ending=["winner", "out", "net", "winner", "other"], ender=["P1", "P2", "P1", "P2", "P1"],
                   winner=["P1", "P1", "P2", "P2", "P1"])
    t = point_sources(r, ["P1", "P2"]).set_index(["player", "source"])
    assert list(t.loc["P1"].index) == ["won: own winner", "won: opponent error", "lost: own error",
                                       "lost: opponent winner"]
    assert t.loc["P1"].share.tolist() == [0.25] * 4
    assert t.groupby(level="player").share.sum().tolist() == pytest.approx([1.0, 1.0])
    assert (t.rallies == 4).all()


def test_landings_are_rotated_to_the_hitters_view():
    rows = [("M1", "MS", "A", "X", "P", 1, "serve", False, 11.0, 3.0, 3.0),  # a serve: left out
            ("M1", "MS", "A", "X", "P", 2, "clear", False, 2.0, 1.0, 10.0),  # far-side hitter: rotated
            ("M1", "MS", "A", "X", "P", 3, "clear", False, 11.0, 1.0, 3.0),  # near-side hitter: as is
            ("M1", "MS", "A", "X", "P", 4, "clear", False, np.nan, 2.0, 10.0)]  # no position: side from landing
    pts = landings(strokes_frame(rows), "X")
    assert np.allclose(pts[["x", "y"]].to_numpy(), [[5.1, 3.4], [1.0, 3.0], [4.1, 3.4]])


def test_landings_drop_strokes_without_a_landing():
    rows = [("M1", "MS", "A", "X", "P", 2, "clear", False, 11.0, np.nan, np.nan),
            ("M1", "MS", "A", "X", "P", 3, "clear", False, 11.0, 1.0, 3.0)]
    pts = landings(strokes_frame(rows), "X")
    assert len(pts) == 1 and not math.isnan(pts.x.iloc[0])
