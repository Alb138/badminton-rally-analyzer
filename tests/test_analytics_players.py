import math

import numpy as np
import pandas as pd
import pytest

from badminton_analyzer.analytics.players import (
    final_margins, landing_zones, landings, margin_split, point_sources, profile_gaps, shared_opponents, shot_mix,
    style_gaps,
)
from tests.analytics_data import rally_rows


def test_margin_split_attributes_the_margin_to_winners_and_errors():
    # (ending, ender, rally winner): P1 hits 5 winners and makes 2 errors; P2 hits 3 winners and makes 6 errors.
    plan = ([("winner", "P1", "P1")] * 5 + [("winner", "P2", "P2")] * 3 + [("out", "P1", "P2")] * 2
            + [("net", "P2", "P1")] * 6 + [("unknown", "P1", "P1"), ("other", "P2", "P1")])
    r = rally_rows(ending=[p[0] for p in plan], ender=[p[1] for p in plan], winner=[p[2] for p in plan])
    per_match, stats = margin_split(r)
    row = per_match.set_index("match_id").loc["M1"]
    assert row[["winner_winners", "loser_winners", "winner_errors", "loser_errors"]].tolist() == [5, 3, 2, 6]
    assert row[["from_winners", "from_errors", "margin"]].tolist() == [2, 4, 6]
    assert stats["share"].value == pytest.approx(4 / 6)
    assert stats["baseline"].value == pytest.approx(8 / 16)  # errors among all winner-or-error rallies
    assert stats["excess"].value == pytest.approx(4 / 6 - 8 / 16)
    assert (stats["winners_gap"].value, stats["errors_gap"].value) == (2, 4)


def test_final_margins_come_from_the_last_score_of_each_set():
    s = pd.DataFrame({"match_id": "M1", "set_id": ["set1", "set1", "set2"], "last": [True, True, True],
                      "score_a": [1, 21, 21], "score_b": [0, 15, 19]})
    assert final_margins(s).to_dict() == {"M1": 8}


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
    serves = [(m, "MS", "A", "P1", "P2", 1, "serve", False, np.nan, np.nan, np.nan) for m in ("M1", "M2")] * 3
    # The rally winner serves next, so match winners serve more: serves mustn't dilute their other shares.
    t = style_gaps(strokes_frame(two_sided_match("M1") + two_sided_match("M2") + serves)).set_index("measure")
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
    serve = [("M1", "MS", "A", "X", "P", 1, "serve", False, np.nan, np.nan, np.nan)]
    every = shot_mix(strokes_frame(MIX + serve), ["X"]).set_index("shot")
    assert "serve" not in every.index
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


def test_landing_zones_split_the_court_and_sum_to_one():
    rows = [("M1", "MS", "A", "X", "P", 2, "clear", False, 11.0, 3.0, y) for y in (-0.3, 1.0, 3.0, 5.5, 7.0)]
    t = landing_zones(strokes_frame(rows), ["X"]).set_index("zone")
    assert list(t.index) == ["long", "back", "middle", "front", "own side"]
    assert t.share.tolist() == pytest.approx([0.2] * 5)
    assert (t.landings == 5).all()


def test_profile_gaps_are_first_player_minus_second():
    y = [("M3", "MS", "A", "Y", "Q", 2, s, False, np.nan, np.nan, np.nan) for s in ["smash", "net", "net", "net"]]
    gaps = profile_gaps("shot", strokes_frame(MIX + y), ("X", "Y")).set_index("shot")
    assert gaps.loc["smash", "diff"] == pytest.approx(2 / 5 - 1 / 4)
    assert gaps.loc["smash", "low"] <= gaps.loc["smash", "diff"] <= gaps.loc["smash", "high"]


def test_players_who_have_met_are_compared_match_by_match():
    # X smashes 25 points more than Y in both of their meetings, so no resample of the matches says otherwise.
    def shots(match, side, hitter, opponent, smashes):
        return [(match, "MS", side, hitter, opponent, 2, "smash" if i < smashes else "net", False, np.nan, np.nan, np.nan)
                for i in range(4)]
    met = [*shots("M1", "A", "X", "Y", 3), *shots("M1", "B", "Y", "X", 2), *shots("M2", "A", "X", "Y", 1), *shots("M2", "B", "Y", "X", 0)]
    smash = profile_gaps("shot", strokes_frame(met), ("X", "Y")).set_index("shot").loc["smash"]
    assert [smash["diff"], smash["low"], smash["high"]] == pytest.approx([0.25, 0.25, 0.25])
