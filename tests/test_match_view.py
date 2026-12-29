"""One match as the full-match page shows it."""
import numpy as np
import pandas as pd

from badminton_analyzer.match_view import CM, STEP_S, match_parts, rally_view, who_is_near
from tests.helpers import build_frames


def strokes(rows):
    """(set, rally, side, hitter_y)"""
    return pd.DataFrame(rows, columns=["set_id", "rally", "side", "hitter_y"])


def rallies(rows):
    """(set, rally, score_a, score_b, winner side) with the score after the rally"""
    return pd.DataFrame(rows, columns=["set_id", "rally", "score_a", "score_b", "won"])


def test_players_change_ends_at_11_in_the_third_game_only():
    r = rallies([("set1", 1, 11, 0, "a"), ("set1", 2, 12, 0, "a"), ("set3", 1, 10, 9, "a"), ("set3", 2, 11, 9, "a"), ("set3", 3, 11, 10, "b")])
    assert match_parts(r).tolist() == ["set1", "set1", "set3", "set3", "set3 after 11"]


def test_one_wrong_position_does_not_put_a_player_on_the_other_side():
    r = rallies([("set1", 1, 1, 0, "a"), ("set1", 2, 2, 0, "a"), ("set2", 1, 0, 1, "b")])
    s = strokes([("set1", 1, "A", 10.0), ("set1", 1, "B", 3.0), ("set1", 2, "A", 3.0), ("set1", 2, "B", np.nan), ("set2", 1, "A", 2.0)])
    assert who_is_near(r, s).tolist() == ["a", "a", "b"]


def frames(n=61, fps=30.0):
    f = build_frames(n, None, (600, 450, 680, 610), (610, 150, 670, 270))
    f["near_court_x"], f["near_court_y"] = 2.0, np.linspace(8, 12, n)  # walks 4 m
    f["far_court_x"], f["far_court_y"] = 4.0, 3.0
    return f


HITS = pd.DataFrame({"hit_frame": [15, 45], "hitter": ["near", "far"]})


def test_a_rally_follows_the_players_not_the_sides():
    for near, me, other in (("a", 0, 1), ("b", 1, 0)):
        v = rally_view(frames(), 30.0, HITS, ["serve", "push_rush"], near)
        assert v["seconds"] == 2.0 and v["near"] == near
        assert abs(v["metres"][me] - 4) < 0.5 and v["metres"][other] == 0
        assert [(s["at"], s["by"], s["name"]) for s in v["shots"]] == [(0.5, me, "serve"), (1.5, other, "push/rush")]
        assert v["shots"][1]["court"] == [4 * CM, 3 * CM]
        assert len(v["paths"][0]) == len(v["paths"][1]) == round(2.0 / STEP_S) + 1
        assert v["paths"][me][0] == [2 * CM, 8 * CM] and v["paths"][other][-1] == [4 * CM, 3 * CM]


def test_a_player_out_of_the_picture_has_no_position_there():
    f = frames()
    f.loc[f.frame >= 30, "far_detected"] = False
    f.loc[f.frame >= 30, ["far_court_x", "far_court_y"]] = np.nan
    v = rally_view(f, 30.0, HITS, ["serve", "net"], "a")
    assert v["paths"][1][2] is not None and v["paths"][1][-1] is None
    assert v["seen"] == [1.0, 0.49] and v["shots"][1]["court"] is None


def test_other_frame_rates_give_the_same_picture():
    a, b = rally_view(frames(61), 30.0, HITS, ["serve", "net"], "a"), rally_view(frames(51), 25.0, HITS.assign(hit_frame=[12, 37]), ["serve", "net"], "a")
    assert len(a["paths"][0]) == len(b["paths"][0]) and abs(a["paths"][0][10][1] - b["paths"][0][10][1]) <= 0.1 * CM
