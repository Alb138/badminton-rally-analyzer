import math

import pandas as pd
import pytest

from badminton_analyzer.analytics.questions import (
    ending_by_shot, is_late_close, pressure, rally_endings, serve_advantage, serve_kinds, serve_parity,
    shot_risk_reward,
)
from tests.analytics_data import rally_rows


def test_rally_endings_shares_by_event_ignore_unknown_endings():
    r = rally_rows(match_id=["M1", "M1", "M2", "M2", "W1", "W2"], event=["MS"] * 4 + ["WS"] * 2,
                   ending=["winner", "out", "net", "unknown", "net", "net"])
    e = rally_endings(r).set_index(["event", "ending"])
    assert list(e.loc["MS"].index) == ["winner", "out", "net", "short", "other"]
    assert e.loc["MS"].share.tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0, 0])
    assert (e.loc["MS"].rallies == 3).all()
    assert e.loc[("WS", "net"), "share"] == 1.0
    assert e.groupby(level="event").share.sum().tolist() == pytest.approx([1.0, 1.0])
    assert (e.low <= e.share).all() and (e.share <= e.high).all()


def test_ending_by_shot_counts_winners_errors_and_others():
    r = rally_rows(last_shot=["smash", "smash", "net", "net", "unknown"],
                   ending=["winner", "out", "net", "other", "winner"])
    t = ending_by_shot(r).set_index("last_shot")
    assert list(t.index) == ["net", "smash"]  # MERGED_CLASSES order; unknown dropped
    assert t.loc["smash", ["winner", "error", "other", "rallies"]].tolist() == [1, 1, 0, 2]
    assert t.loc["net", ["winner", "error", "other", "rallies"]].tolist() == [0, 1, 1, 2]


def test_shot_risk_reward_counts_only_the_rally_ending_stroke():
    rallies = rally_rows(ending=["winner", "out", "unknown", "winner"])
    shots = {1: ["serve", "smash"], 2: ["serve", "smash", "smash"], 3: ["serve", "smash"], 4: ["serve", "smash", "clear"]}
    strokes = pd.DataFrame([{"match_id": "M1", "set_id": "set1", "rally": rally, "event": "MS", "shot": shot,
                             "last": i == len(seq) - 1} for rally, seq in shots.items() for i, shot in enumerate(seq)])
    t = shot_risk_reward(strokes, rallies).set_index("shot")
    assert t.loc["smash", "strokes"] == 4  # the smash in the unknown-ending rally isn't counted
    assert t.loc["smash", "win"] == 0.25
    assert t.loc["smash", "err"] == 0.25
    assert t.loc["clear", ["strokes", "win", "err"]].tolist() == [1, 1.0, 0.0]
    assert list(t.index) == ["serve", "smash", "clear"]
    assert t.loc["smash", ["net", "net_low", "net_high"]].tolist() == [0.0, 0.0, 0.0]  # wins minus errors
    assert t.loc["clear", "net"] == 1.0


def test_serve_advantage_by_length_bin():
    r = rally_rows(length=[2, 5, 15, 8], server="P1", winner=["P1", "P2", "P1", None])
    t = serve_advantage(r).set_index("length")
    assert list(t.index) == ["all", "1-4", "5-8", "9-12", "13+"]
    assert t.loc["all", "server_win"] == pytest.approx(2 / 3)
    assert t.loc["all", "rallies"] == 3
    assert t.loc[["1-4", "5-8", "13+"], "server_win"].tolist() == [1.0, 0.0, 1.0]
    assert t.loc["9-12", "rallies"] == 0 and math.isnan(t.loc["9-12", "server_win"])


def test_serve_kinds_share_and_server_win():
    r = rally_rows(serve_kind=["short", "short", "long", "unknown"], server="P1", winner=["P1", "P2", "P1", "P2"])
    t = serve_kinds(r).set_index("serve_kind")
    assert list(t.index) == ["short", "long", "unknown"]
    assert t.share.tolist() == [0.5, 0.25, 0.25]
    assert t.server_win.tolist() == [0.5, 1.0, 0.0]
    assert t.rallies.tolist() == [2, 1, 1]


def test_pressure_uses_the_score_before_the_rally():
    r = rally_rows(score_a_before=[17, 19, 16, 20, 0, 0], score_b_before=[18, 19, 20, 17, 0, 0],
                   ending=["out", "net", "winner", "winner", "winner", "out"], length=[4, 6, 10, 10, 10, 10])
    assert is_late_close(r).tolist() == [True, True, False, False, False, False]
    t = pressure(r).set_index("measure")
    assert t.loc["error_share", ["late_close", "other", "diff"]].tolist() == pytest.approx([1.0, 0.25, 0.75])
    assert t.loc["mean_length", ["late_close", "other", "diff"]].tolist() == pytest.approx([5.0, 10.0, -5.0])
    assert t.loc["error_share", ["late_close_rallies", "other_rallies"]].tolist() == [2, 4]
    assert t.loc["error_share", "late_close_matches"] == 1


def test_length_and_serve_type_leave_out_rallies_with_no_recorded_ending():
    r = rally_rows(complete=[True, True, False], length=[2, 6, 1], serve_kind=["short", "long", "unknown"],
                   ending=["winner", "out", "unknown"], winner=["P1", "P2", "P1"])
    by_length = serve_advantage(r).set_index("length")
    assert by_length.loc["1-4", "rallies"] == 1  # the labels stop early in the third rally: its length isn't known
    assert by_length.loc["all", "rallies"] == 3  # its server and winner are
    assert serve_kinds(r).rallies.tolist() == [1, 1, 0]
    length = pressure(r).set_index("measure").loc["mean_length"]
    assert (length.other, length.other_rallies) == (4.0, 2)


def test_serve_parity_splits_odd_and_even_lengths():
    r = rally_rows(complete=[True, True, True, False], length=[1, 3, 4, 1], server="P1", winner=["P1", "P2", "P1", "P1"])
    t = serve_parity(r).set_index("length")
    assert t.loc["odd", ["server_win", "rallies"]].tolist() == [0.5, 2]
    assert t.loc["even", ["server_win", "rallies"]].tolist() == [1.0, 1]
