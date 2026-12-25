import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from badminton_analyzer.hit_eval import calibration_from_corners
from badminton_analyzer.pipeline import load_pipeline_config
from badminton_analyzer.pose import PersonDetection
from badminton_analyzer.position_eval import (
    by_depth, evaluate_positions, labelled_positions, movement, score_positions,
)
from badminton_analyzer.video_io import read_frames
from tests.helpers import CONFIG, make_video

ROOT = Path(__file__).parents[1]
# 1 px = 1 cm on a 1280x720 frame would not fit the court, so the test court is 2 cm per pixel.
CORNERS = {"upleft_x": 100, "upleft_y": 20, "upright_x": 405, "upright_y": 20,
           "downright_x": 405, "downright_y": 690, "downleft_x": 100, "downleft_y": 690}


def px(x_m, y_m):
    return 100 + x_m * 50, 20 + y_m * 50


def rally_labels(rows):
    """rows: (frame_num, hitter (x, y) in metres or None, opponent (x, y) or None)."""
    out = []
    for frame, hitter, opponent in rows:
        hx, hy = px(*hitter) if hitter else (np.nan, np.nan)
        ox, oy = px(*opponent) if opponent else (np.nan, np.nan)
        out.append({"match_id": "M", "set_id": "set1", "rally": 1, "ball_round": len(out) + 1, "frame_num": frame,
                    "time": f"0:00:{frame // 25:02d}", "player_location_x": hx, "player_location_y": hy,
                    "opponent_location_x": ox, "opponent_location_y": oy})
    return pd.DataFrame(out)


def test_labels_become_metres_on_the_players_own_side():
    cal = calibration_from_corners(CORNERS, 1280, 720)
    rally = rally_labels([(260, (3.0, 10.0), (2.0, 3.0)), (280, (2.5, 3.5), (3.0, 9.0))])
    t, left_out = labelled_positions(rally, 25, 10.0, 25.0, cal, 1280, 720)
    assert left_out == {"no_position": 0, "same_side": 0}
    t = t.set_index(["frame", "side"])
    assert t.loc[(10, "near")].tolist() == pytest.approx([3.0, 10.0], abs=1e-3)
    assert t.loc[(10, "far")].tolist() == pytest.approx([2.0, 3.0], abs=1e-3)
    assert t.loc[(30, "far")].tolist() == pytest.approx([2.5, 3.5], abs=1e-3)  # the hitter is the far player now
    assert t.loc[(30, "near")].tolist() == pytest.approx([3.0, 9.0], abs=1e-3)


def test_labels_with_no_position_or_both_players_on_one_side_are_left_out_and_counted():
    cal = calibration_from_corners(CORNERS, 1280, 720)
    rally = rally_labels([(250, None, (2.0, 3.0)), (260, (3.0, 9.0), (3.0, 10.0)), (270, (3.0, 9.0), (3.0, 3.0))])
    t, left_out = labelled_positions(rally, 25, 10.0, 25.0, cal, 1280, 720)
    assert t.frame.tolist() == [20, 20]
    assert left_out == {"no_position": 1, "same_side": 1}


def test_read_frames_returns_only_the_wanted_frames(tmp_path):
    video = make_video(tmp_path / "v.mp4", n_frames=20)
    got = read_frames(video, [3, 11, 50])
    assert sorted(got) == [3, 11]  # frame 50 is past the end
    assert abs(int(got[11][45, 80, 0]) - 77) <= 4  # make_video paints frame i with grey (i * 7)


class OnlyNear:
    """Finds the near player 0.5 m to the right of where they stand, and never the far one."""

    def detect_batch(self, frames):
        x, y = px(3.5, 10.0)
        return [[PersonDetection(np.array([x - 10, y - 60, x + 10, y]), np.zeros((17, 3)), 0.9)] for _ in frames]


def test_evaluation_uses_the_pipelines_detection_and_marks_unseen_players(tmp_path):
    make_video(tmp_path / "M" / "a.mp4", n_frames=40, size=(1280, 720), fps=25.0)
    manifest = pd.DataFrame([
        {"match_id": "M", "set_id": "set1", "rally": 1, "start_s": 10.0, "file": "M/a.mp4", "status": "ok"},
        {"match_id": "M", "set_id": "set1", "rally": 2, "start_s": 50.0, "file": "M/gone.mp4", "status": "ok"}])
    strokes = rally_labels([(260, (3.0, 10.0), (2.0, 3.0)), (285, (2.5, 3.5), (3.0, 10.0)), (286, None, (2.0, 3.0)),
                            (300, (3.0, 10.0), (2.0, 3.0))])  # the last one is past the end of the 40-frame clip
    strokes = pd.concat([strokes, strokes.assign(rally=2, frame_num=1260, time="0:00:50")])
    rows, info = evaluate_positions(manifest, tmp_path, strokes, pd.DataFrame([CORNERS], index=["M"]), OnlyNear(),
                                      load_pipeline_config(CONFIG), progress=None)
    near, far = rows[rows.side == "near"], rows[rows.side == "far"]
    assert len(near) == len(far) == 2
    assert near.x.tolist() == pytest.approx([3.5, 3.5], abs=0.03) and near.label_x.tolist() == pytest.approx([3, 3], abs=0.01)
    assert far.x.isna().all()
    assert len(info["failed_clips"]) == 1 and "gone.mp4" in info["failed_clips"][0]  # reported, not fatal
    assert info["hits"] == 4 and info["left_out"] == {"no_position": 1, "same_side": 0, "past_end": 1}


def test_score_counts_unseen_players_in_seen_but_not_in_the_error():
    rows = pd.DataFrame({"label_x": [0.0, 0.0, 0.0, 0.0], "label_y": [1.0, 1.0, 1.0, 1.0],
                         "x": [0.3, 0.0, 3.0, np.nan], "y": [1.4, 1.1, 5.0, np.nan]})
    s = score_positions(rows)
    assert s["n"] == 4 and s["seen"] == 0.75
    assert s["median_m"] == pytest.approx(0.5) and s["within_1m"] == pytest.approx(2 / 3)
    assert s["found_within_1m"] == 0.5  # of every labelled position, the missed one included
    assert s["away_m"] == pytest.approx(-0.4)  # median of label_y - y: these sit nearer the camera than the label
    empty = score_positions(rows.iloc[0:0])
    assert empty["n"] == 0 and math.isnan(empty["seen"]) and math.isnan(empty["median_m"])


def test_depth_is_measured_from_each_players_own_back_line():
    rows = pd.DataFrame({"side": ["near", "near", "far", "far"], "label_x": 3.0, "label_y": [13.0, 8.0, 0.4, 0.5],
                         "x": [3.0, 3.0, 3.0, np.nan], "y": [12.0, 8.3, 0.1, np.nan]})
    t = by_depth(rows).set_index("metres")
    assert t.loc["under 1", "near_found"] == 1.0 and t.loc["under 1", "near_away_m"] == pytest.approx(1.0)
    assert t.loc["5 or more", "near_away_m"] == pytest.approx(-0.3)
    assert t.loc["under 1", "far_found"] == 0.5 and t.loc["under 1", "far_away_m"] == pytest.approx(0.3)
    assert math.isnan(t.loc["2-3", "far_found"])  # nobody labelled there


def test_movement_compares_hit_to_hit_distances_within_a_rally():
    rows = pd.DataFrame({"match_id": "M", "set_id": "set1", "rally": [1, 1, 1, 1, 2], "frame": [1, 5, 9, 12, 1],
                         "side": "near", "label_x": 0.0, "label_y": [8.0, 10.0, 9.0, 12.0, 12.0], "x": 0.0,
                         "y": [8.0, 9.0, np.nan, 11.0, 7.0]})
    m = movement(rows)
    assert (m["pairs"], m["label_m"], m["found_m"]) == (1, 2.0, 1.0)  # only the first two are found back to back


def test_score_command_writes_every_table_and_what_was_left_out(tmp_path):
    csv = tmp_path / "positions_eval.csv.gz"
    pd.DataFrame({"match_id": ["A", "A", "B", "B"], "set_id": "set1", "rally": 1, "frame": [5, 5, 9, 9],
                  "side": ["near", "far"] * 2, "label_x": 3.0, "label_y": [10.0, 3.0] * 2, "x": [3.0, 3.0, 3.0, np.nan],
                  "y": [10.5, 4.5, 10.1, np.nan]}).to_csv(csv, index=False)
    (tmp_path / "positions_run.json").write_text(json.dumps({
        "rallies": 3, "failed_clips": [], "hits": 5, "left_out": {"no_position": 2, "same_side": 1, "past_end": 0},
        "pose_weights": "p.pt", "date": "2026-12-25", "commit": "abc1234"}), encoding="utf-8")
    page = tmp_path / "positions.md"
    subprocess.run([sys.executable, "scripts/eval_positions.py", "score", "--input", str(csv), "--out", str(page)],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    text = page.read_text(encoding="utf-8")
    assert "| near player | 2 | 100.0% | 0.30 m |" in text
    assert "| far player | 2 | 50.0% | 1.50 m | 1.50 m | 0.0% | 0.0% |" in text
    assert "| near player | -0.30 m |" in text and "| far player | -1.50 m |" in text  # away from the camera
    assert "2 of the 5 labelled hits" in text and "2 have no labelled position" in text
    assert "1 has both players" in text and "2 of the 3 rallies" in text
    assert "| B | 100.0% | 0.10 m | 0.0% | – |" in text  # each match shows the two players separately
    assert "<!-- results:start -->" in text
