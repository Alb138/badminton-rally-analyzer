import json

import numpy as np
import pandas as pd
import pytest

from badminton_analyzer.rally_view import view_data
from badminton_analyzer.schema import SHOT_COLUMNS, empty_frames_table, empty_shots_table
from badminton_analyzer.stats import rally_stats, running_distance


def walking(n=60, step=0.05):
    """Both players seen in every frame; the near one walks sideways."""
    f = empty_frames_table(n)
    for pid, y in (("near", 10.0), ("far", 3.0)):
        f[f"{pid}_detected"] = True
        f[f"{pid}_court_x"], f[f"{pid}_court_y"] = 1.0, y
        f[f"{pid}_x1"], f[f"{pid}_y1"], f[f"{pid}_x2"] = 100.0, 50.0, 180.0
        f[f"{pid}_kpts"] = [[10.4, 20.6, 0.9] * 16 + [1.0, 2.0, 0.1] for _ in range(n)]
    f["near_court_x"] = np.arange(n) * step
    return f


def test_the_running_distance_ends_at_the_reported_one():
    f = walking()
    f.loc[20:23, "near_detected"] = False
    run = running_distance(f, "near", 30.0)
    assert len(run) == len(f) and run[0] == 0 and (np.diff(run) >= 0).all()
    assert run[-1] > 1 and round(run[-1], 3) == rally_stats(f, empty_shots_table(), 30.0)["players"]["near"]["distance_m"]


def test_the_view_has_every_frame_and_leaves_out_what_was_not_seen():
    f = walking()
    f.loc[5, ["shuttle_visible", "shuttle_x", "shuttle_y"]] = [True, 640.2, 100.7]
    f.loc[7, "far_detected"] = False
    shots = pd.DataFrame([(0, 30, "near", "push_rush", 1.5, 10.0)], columns=SHOT_COLUMNS)
    v = json.loads(json.dumps(view_data(f, shots, 30.0, (1280, 720)), allow_nan=False))
    assert (v["fps"], v["frames"], v["width"], v["height"]) == (30.0, 60, 1280, 720)
    assert v["shuttle"][5] == [640, 101] and v["shuttle"][6] is None
    near, far = v["players"]["near"], v["players"]["far"]
    assert near["joints"][0][0] == [10, 21] and near["joints"][0][16] is None  # an unsure joint isn't drawn
    assert far["joints"][7] is None and far["court"][7] is None and far["court"][8] == [1.0, 3.0]
    assert near["head"][0] == [140, 50] and near["distance"][-1] == pytest.approx(running_distance(f, "near", 30.0)[-1], abs=0.01)
    assert v["shots"] == [{"frame": 30, "player": "near", "name": "push/rush", "court": [1.5, 10.0]}]
    assert all(0 <= a < 17 and 0 <= b < 17 for a, b in v["bones"])
