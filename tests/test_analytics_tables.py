from pathlib import Path

import numpy as np
import pytest

from badminton_analyzer.analytics.tables import build_rallies, build_strokes, load_events
from badminton_analyzer.data.shuttleset import load_shot_class_map
from tests.analytics_data import homography_frame, matches_frame, raw_frame, raw_rally

ROOT = Path(__file__).parents[1]
CLASS_MAP = load_shot_class_map(ROOT / "configs" / "shot_classes.yaml")
EVENTS = {"Win A": "MS", "Lose B": "MS"}
WINNER = "對手落地致勝"  # the rally ended on the last hitter's winner
OUT = "出界"  # the last hitter hit it out


def strokes_of(rallies, events=EVENTS):
    return build_strokes(raw_frame(rallies), matches_frame([("M1", "Win A", "Lose B")]), homography_frame(["M1"]),
                         CLASS_MAP, events)


def rallies_of(rallies):
    return build_rallies(strokes_of(rallies)).set_index(["set_id", "rally"])


def test_strokes_map_sides_to_names_events_and_court_metres():
    s = strokes_of([raw_rally("M1", "set1", 1, "ABA", (1, 0), WINNER, "A", types=["發短球", "未知球種", "殺球"])])
    assert list(s.hitter) == ["Win A", "Lose B", "Win A"]
    assert list(s.opponent) == ["Lose B", "Win A", "Lose B"]
    assert list(s.event) == ["MS"] * 3
    assert list(s.stroke) == [1, 2, 3]
    assert s.land_x.tolist() == pytest.approx([3.05] * 3, abs=1e-4)
    assert s.land_y.tolist() == pytest.approx([3.35] * 3, abs=1e-4)
    assert s.hitter_y.tolist() == pytest.approx([10.0] * 3, abs=1e-4)
    assert list(s["last"]) == [False, False, True]
    assert list(s.shot) == ["serve", "unknown", "smash"]


def test_first_stroke_is_a_serve_whatever_its_label():
    s = strokes_of([raw_rally("M1", "set1", 1, "AB", (1, 0), OUT, "A", types=["未知球種", "殺球"])])
    assert list(s.shot) == ["serve", "smash"]
    assert s.raw_type.iloc[0] == "未知球種"


def test_missing_pixel_positions_stay_missing_in_metres():
    s = strokes_of([raw_rally("M1", "set1", 1, "AB", (1, 0), OUT, "A", landing_px=None, location_px=None)])
    assert s[["land_x", "land_y", "hitter_x", "hitter_y"]].isna().all().all()


def test_a_raw_type_missing_from_the_class_map_raises():
    with pytest.raises(ValueError, match="新球種"):
        strokes_of([raw_rally("M1", "set1", 1, "AB", (1, 0), OUT, "A", types=["發短球", "新球種"])])


def test_a_player_missing_from_the_events_raises():
    with pytest.raises(ValueError, match="Lose B"):
        strokes_of([raw_rally("M1", "set1", 1, "AB", (1, 0), OUT, "A")], events={"Win A": "MS"})


def test_load_events_rejects_an_event_other_than_ms_or_ws(tmp_path):
    path = tmp_path / "players.yaml"
    path.write_text("Win A: MS\nLose B: XD\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Lose B"):
        load_events(path)


def test_committed_players_file_has_27_players_11_in_womens_singles():
    events = load_events(ROOT / "configs" / "shuttleset_players.yaml")
    assert len(events) == 27
    assert sum(v == "WS" for v in events.values()) == 11


def test_rally_winner_comes_from_the_score_change_even_without_getpoint():
    r = rallies_of([raw_rally("M1", "set1", 1, "AB", (1, 0), OUT),
                    raw_rally("M1", "set1", 2, "ABAB", (1, 1), WINNER)])
    assert r.winner.tolist() == ["Win A", "Lose B"]
    assert r.ending.tolist() == ["out", "winner"]
    assert r.length.tolist() == [2, 4]
    assert r.ender.tolist() == ["Lose B", "Lose B"]


def test_a_score_jump_falls_back_to_getpoint_then_none():
    r = rallies_of([raw_rally("M1", "set1", 1, "AB", (1, 0), OUT),
                    raw_rally("M1", "set1", 2, "AB", (3, 0), OUT, getpoint="A"),
                    raw_rally("M1", "set1", 3, "AB", (5, 0), OUT)])
    assert r.winner.tolist()[:2] == ["Win A", "Win A"]
    assert r.winner.iloc[2] is None
    assert r.ending.iloc[2] == "unknown"
    assert r.ending_issue.iloc[2] == "conflict"


def test_score_before_the_first_rally_of_a_set_is_zero():
    r = rallies_of([raw_rally("M1", "set1", 1, "AB", (1, 0), OUT),
                    raw_rally("M1", "set1", 2, "AB", (1, 1), WINNER),
                    raw_rally("M1", "set2", 1, "AB", (0, 1), WINNER)])
    assert r.score_a_before.tolist() == [0, 1, 0]
    assert r.score_b_before.tolist() == [0, 0, 0]


def test_endings_that_contradict_the_point_winner_are_unknown_and_flagged():
    r = rallies_of([raw_rally("M1", "set1", 1, "AB", (0, 1), OUT)])  # B hit it out, yet B got the point
    assert r.winner.iloc[0] == "Lose B"
    assert r.ending.iloc[0] == "unknown"
    assert r.ending_issue.iloc[0] == "conflict"


def test_missing_end_reason_is_unknown_and_flagged_missing():
    r = rallies_of([raw_rally("M1", "set1", 1, "AB", (1, 0))])
    assert r.winner.iloc[0] == "Win A"
    assert r.ending.iloc[0] == "unknown"
    assert r.ending_issue.iloc[0] == "missing"


def test_an_unknown_end_reason_raises():
    with pytest.raises(ValueError, match="新原因"):
        rallies_of([raw_rally("M1", "set1", 1, "AB", (1, 0), "新原因")])


def test_server_is_the_first_hitter_and_serve_kind_comes_from_the_raw_type():
    r = rallies_of([raw_rally("M1", "set1", 1, "AB", (1, 0), OUT, types=["發短球", "殺球"]),
                    raw_rally("M1", "set1", 2, "BA", (2, 0), WINNER, types=["發長球", "殺球"]),
                    raw_rally("M1", "set1", 3, "AB", (3, 0), OUT, types=["未知球種", "殺球"])])
    assert r.server.tolist() == ["Win A", "Lose B", "Win A"]
    assert r.receiver.tolist() == ["Lose B", "Win A", "Lose B"]
    assert r.serve_kind.tolist() == ["short", "long", "unknown"]
    assert r.match_winner.tolist() == ["Win A"] * 3
    assert r.last_shot.tolist() == ["smash"] * 3
    assert np.all(r.event == "MS")


def test_an_exact_duplicate_stroke_is_dropped():
    rally = raw_rally("M1", "set1", 1, "ABA", (1, 0), WINNER)
    s = strokes_of([rally + [dict(rally[1])]])  # ShuttleSet repeats one stroke row exactly in one match
    assert list(s.stroke) == [1, 2, 3]
    assert build_rallies(s).length.tolist() == [3]


def test_unlabelled_points_are_points_in_the_final_scores_with_no_labelled_rally():
    from badminton_analyzer.analytics.tables import unlabelled_points
    s = strokes_of([raw_rally("M1", "set1", 1, "AB", (1, 0), OUT),
                    raw_rally("M1", "set1", 2, "AB", (3, 0), OUT, getpoint="A"),  # one rally missing before this
                    raw_rally("M1", "set2", 1, "AB", (0, 1), WINNER)])
    t = unlabelled_points(s, build_rallies(s)).set_index("event")
    assert t.loc["MS", ["points", "rallies", "unlabelled"]].tolist() == [4, 3, 1]


def test_a_rally_with_no_recorded_ending_is_incomplete():
    r = rallies_of([raw_rally("M1", "set1", 1, "A", (1, 0), types=["未知球種"]),  # only the serve is labelled
                    raw_rally("M1", "set1", 2, "AB", (2, 0), OUT),
                    raw_rally("M1", "set1", 3, "AB", (2, 1), OUT)])  # contradicts the point winner, but it ended
    assert r.complete.tolist() == [False, True, True]
