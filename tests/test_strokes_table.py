import numpy as np
import pandas as pd

from badminton_analyzer.data.shuttleset import MERGED_CLASSES
from badminton_analyzer.strokes.table import annotation_fps, build_stroke_table, video_frame, window_frames


def strokes(rows):  # rows: (set, rally, round, frame, time, player, type, x, y)
    return pd.DataFrame(rows, columns=["set_id", "rally", "ball_round", "frame_num", "time", "player", "type",
                                       "player_location_x", "player_location_y"]).assign(match_id="M")


def test_annotation_fps_from_frames_and_time():
    s = strokes([("set1", 1, 1, 100, "0:00:04", "A", "smash", 1, 1), ("set1", 1, 2, 1600, "0:01:04", "B", "lob", 1, 1)])
    assert annotation_fps(s) == 25


def test_stroke_table_maps_classes_and_drops_excluded():
    s = strokes([("set1", 1, 1, 100, "0:00:04", "A", "s", 10, 20), ("set1", 1, 2, 130, "0:00:05", "B", "u", 30, 40),
                 ("set1", 1, 3, 1600, "0:01:04", "A", "l", 50, 60)])
    t = build_stroke_table(s, {"s": "smash", "u": "_exclude", "l": "lob"})
    assert t["shot_class"].tolist() == ["smash", "lob"]
    assert t["label"].tolist() == [MERGED_CLASSES.index("smash"), MERGED_CLASSES.index("lob")]
    assert t["stroke_id"].iloc[0] == "M|set1|1|1" and (t["ann_fps"] == 25).all()


def test_missing_location_filled_from_same_player_in_rally():
    s = strokes([("set1", 1, 1, 100, "0:00:04", "A", "s", 10, 20), ("set1", 1, 2, 130, "0:00:05", "B", "s", 30, 40),
                 ("set1", 1, 3, 160, "0:00:06", "A", "s", np.nan, np.nan),
                 ("set1", 2, 1, 1600, "0:01:04", "A", "s", np.nan, np.nan)])
    t = build_stroke_table(s, {"s": "smash"}).set_index("stroke_id")
    assert t.loc["M|set1|1|3", ["player_x", "player_y"]].tolist() == [10, 20]  # A's location from round 1
    assert np.isnan(t.loc["M|set1|2|1", "player_x"])  # another rally has no A location -> stays NaN


def test_frame_mapping_and_window():
    assert video_frame(250, 25, 50) == 500 and video_frame(300, 30, 25) == 250
    w = window_frames(1000, 25.0)
    assert len(w) == 32 and w[16] == 1000 and w[0] == 984 and w[-1] == 1015
    assert window_frames(1000, 30.0)[0] == 981  # -0.64 s at 30 fps
