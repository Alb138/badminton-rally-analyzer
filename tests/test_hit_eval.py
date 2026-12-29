import dataclasses

import numpy as np
import pandas as pd
import pytest
import yaml

from badminton_analyzer.court import COURT_LENGTH_M, image_to_court
from badminton_analyzer.hits import HitParams
from badminton_analyzer.hit_eval import (calibration_from_corners, hitter_side, match_hits, score_hits,
                                         true_hits_for_rally)
from badminton_analyzer.pipeline import build_frames_table, run_pipeline
from badminton_analyzer.court import calibrate
from badminton_analyzer.shots import UnknownShotClassifier
from tests.helpers import CLICKS_160, CONFIG, FakePose, FakeTracker, make_video, rule_config

FUZHOU = {"upleft_x": 407.6, "upright_x": 867.0, "downleft_x": 307.2, "downright_x": 973.0,
          "upleft_y": 308.6, "upright_y": 307.4, "downleft_y": 671.2, "downright_y": 669.4}


def test_match_hits_is_one_to_one_within_tolerance():
    tp, fp, fn, pairs = match_hits([10, 12, 50], [11, 40], tolerance=5)
    assert (tp, fp, fn) == (1, 2, 1) and pairs == [(10, 11)]


def test_match_hits_prefers_the_closest_pair():
    tp, fp, fn, pairs = match_hits([10, 14], [13], tolerance=5)
    assert (tp, fp, fn) == (1, 1, 0) and pairs == [(14, 13)]


def test_hitter_side_from_court_y():
    assert hitter_side(9.0) == "near" and hitter_side(3.0) == "far" and hitter_side(float("nan")) == ""


def test_calibration_from_corners_scales_to_the_clip():
    full = calibration_from_corners(FUZHOU, 1280, 720)
    half = calibration_from_corners(FUZHOU, 640, 360)
    assert np.allclose(half.image_points, full.image_points / 2)
    near_left = image_to_court(full, np.array([[307.2, 671.2]]))[0]
    assert near_left == pytest.approx([0.0, COURT_LENGTH_M], abs=1e-6)


def test_true_hits_are_mapped_into_the_clip_with_sides():
    rally = pd.DataFrame({"frame_num": [500, 525], "player_location_x": [640.0, np.nan],
                          "player_location_y": [650.0, np.nan]})
    cal = calibration_from_corners(FUZHOU, 1280, 720)
    frames, sides = true_hits_for_rally(rally, ann_fps=25, clip_start_s=18.0, clip_fps=25.0, calibration=cal,
                                        width=1280, height=720)
    assert frames == [50, 75] and sides == ["near", ""]


def test_score_hits_counts_and_hitter_accuracy():
    rows = pd.DataFrame({"match_id": ["M", "M"], "rally": [1, 2], "true_frames": ["10 40", "5"],
                         "pred_frames": ["11 70", np.nan], "pred_hitters": ["near far", np.nan],
                         "true_sides": ["far ?", "near"]})
    s = score_hits(rows, tolerance=5)
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 2)
    assert s["precision"] == pytest.approx(0.5) and s["recall"] == pytest.approx(1 / 3)
    assert s["hitter_accuracy"] == 0.0 and s["hitter_pairs"] == 1  # matched pair (11, 10): near vs far


def test_build_frames_table_matches_run_pipeline(tmp_path):
    video = make_video(tmp_path / "rally.mp4", n_frames=60)
    cfg = rule_config()
    out = run_pipeline(video, calibrate(CLICKS_160), tmp_path / "out", FakeTracker(), FakePose(),
                       UnknownShotClassifier(), cfg)
    frames = build_frames_table(video, calibrate(CLICKS_160), FakeTracker(), FakePose(), cfg)
    pd.testing.assert_frame_equal(frames.reset_index(drop=True), pd.read_parquet(out.frames_path),
                                  check_dtype=False)


def test_evaluate_rallies_writes_one_row_per_rally_and_resumes(tmp_path):
    from badminton_analyzer.hit_eval import evaluate_rallies
    make_video(tmp_path / "clips" / "M" / "00010.000.mp4", n_frames=60, size=(160, 90), fps=25.0)
    manifest = pd.DataFrame([
        {"match_id": "M", "set_id": "set1", "rally": 1, "start_s": 10.0, "file": "M/00010.000.mp4", "status": "ok"},
        {"match_id": "M", "set_id": "set1", "rally": 2, "start_s": 50.0, "file": "M/00050.000.mp4", "status": "ok"},
    ])
    strokes = pd.DataFrame({"match_id": "M", "set_id": "set1", "rally": [1, 1, 2], "ball_round": [1, 2, 1],
                            "frame_num": [260, 280, 1260], "time": ["0:00:10", "0:00:11", "0:00:50"], "player_location_x": [640.0, 640.0, 640.0],
                            "player_location_y": [650.0, 320.0, 650.0]})
    homography = pd.DataFrame([FUZHOU], index=["M"])
    cfg = rule_config()
    out = tmp_path / "hits_eval.csv"
    rows = evaluate_rallies(manifest, tmp_path / "clips", strokes, homography, FakeTracker(), FakePose(), cfg, out,
                            progress=None)
    assert len(rows) == 2 and rows.loc[0, "true_frames"] == "10 30" and rows.loc[0, "true_sides"] == "near far"
    assert rows.loc[0, "error"] == "" and rows.loc[0, "pred_frames"] != ""
    assert rows.loc[1, "error"].startswith("FileNotFoundError")  # missing clip: reported, run continues

    class NoCalls:
        def track(self, video_path):
            raise AssertionError("finished rallies are not run again")

    again = evaluate_rallies(manifest, tmp_path / "clips", strokes, homography, NoCalls(), FakePose(), cfg, out,
                             progress=None)
    assert len(again) == 2


def test_saved_tables_give_the_same_hits_without_the_videos(tmp_path):
    from badminton_analyzer.hit_eval import evaluate_rallies, redetect
    make_video(tmp_path / "clips" / "M" / "00010.000.mp4", n_frames=60, size=(160, 90), fps=25.0)
    manifest = pd.DataFrame([{"match_id": "M", "set_id": "set1", "rally": r, "start_s": 10.0, "file": f"M/000{r}0.000.mp4", "status": "ok"}
                             for r in (1, 2)])
    strokes = pd.DataFrame({"match_id": "M", "set_id": "set1", "rally": [1, 2], "ball_round": 1, "frame_num": [260, 1260], "time": ["0:00:10", "0:00:50"],
                            "player_location_x": 640.0, "player_location_y": 650.0})
    cfg = rule_config()
    rows = evaluate_rallies(manifest, tmp_path / "clips", strokes, pd.DataFrame([FUZHOU], index=["M"]), FakeTracker(), FakePose(), cfg,
                            tmp_path / "hits_eval.csv", progress=None, tables=tmp_path / "tables")
    assert rows.loc[0, "pred_frames"] != "" and rows.loc[1, "error"]
    pd.testing.assert_frame_equal(redetect(rows, tmp_path / "tables", cfg.hits), rows)
    none = redetect(rows, tmp_path / "tables", dataclasses.replace(cfg.hits, max_hitter_dist_frac=-1.0))
    assert none.loc[0, "pred_frames"] == "" and none.loc[0, "true_frames"] == rows.loc[0, "true_frames"]


def test_eval_hits_score_writes_overall_and_per_match_tables(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).parents[1]
    csv = tmp_path / "hits_eval.csv"
    pd.DataFrame({"match_id": ["A", "A", "B"], "set_id": "set1", "rally": [1, 2, 1],
                  "true_frames": ["10 40", "5", "7"], "true_sides": ["far near", "near", "far"],
                  "pred_frames": ["11 41", "", "30"], "pred_hitters": ["far far", "", "near"],
                  "error": ["", "", ""]}).to_csv(csv, index=False)
    out = tmp_path / "hits.md"
    subprocess.run([sys.executable, "scripts/eval_hits.py", "score", "--input", str(csv), "--out", str(out)],
                   cwd=root, check=True, capture_output=True, text=True)
    text = out.read_text(encoding="utf-8")
    assert "| all rallies | 3 | 2 | 1 | 2 | 0.667 | 0.500 | 0.571 | 0.500 (2) |" in text
    assert "| A |" in text and "| B |" in text and "<!-- results:start -->" in text


def test_eval_hits_redetect_scores_a_new_rule_from_saved_tables(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path
    from tests.helpers import build_frames, polyline
    src, out = tmp_path / "run", tmp_path / "new" / "hits_eval.csv"
    table = src / "tables" / "A" / "set1_1.parquet"
    table.parent.mkdir(parents=True)
    path = polyline([(0, (640, 200)), (30, (640, 470)), (60, (640, 200))])
    build_frames(61, path, (600, 450, 680, 610), (610, 150, 670, 270)).assign(fps=30.0, height=720).to_parquet(table)
    pd.DataFrame({"match_id": ["A"], "set_id": "set1", "rally": 1, "true_frames": "0 30", "true_sides": "far near",
                  "pred_frames": "", "pred_hitters": "", "error": ""}).to_csv(src / "hits_eval.csv", index=False)
    (src / "hits_run.json").write_text(json.dumps({"tracker": {"kind": "tracknet"}, "pose_weights": "p.pt", "commit": "abc1234",
                                                   "hits": {"old": 1}, "date": "2026-12-28"}), encoding="utf-8")
    root = Path(__file__).parents[1]
    run = lambda *a: subprocess.run([sys.executable, "scripts/eval_hits.py", *map(str, a)], cwd=root, check=True, capture_output=True, text=True)
    config = tmp_path / "rule.yaml"
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config.write_text(yaml.safe_dump({**raw, "hits": {"kind": "rule"}}), encoding="utf-8")
    run("redetect", "--input", src / "hits_eval.csv", "--tables", src / "tables", "--config", config, "--out", out)
    row = pd.read_csv(out, dtype=str).iloc[0]
    assert row["pred_hitters"] == "far near" and row["true_frames"] == "0 30"
    info = json.loads((out.parent / "hits_run.json").read_text(encoding="utf-8"))
    assert info["hits"] == dataclasses.asdict(HitParams()) and info["commit"] == "abc1234" and info["hits_commit"]
    run("score", "--input", out, "--out", tmp_path / "hits.md")
    assert f"hits found from its saved tables with the rule at commit {info['hits_commit']}" in (tmp_path / "hits.md").read_text(encoding="utf-8")


def test_shares_cover_every_match_once_with_about_the_same_work():
    from badminton_analyzer.hit_eval import share_of_matches
    manifest = pd.DataFrame({"match_id": ["A"] * 3 + ["B"] * 2 + ["C", "D"], "clip_frames": [300, 300, 300, 400, 300, 500, 200]})
    parts = [share_of_matches(manifest, i, 2) for i in (1, 2)]
    assert sorted(parts[0] + parts[1]) == ["A", "B", "C", "D"]
    frames = manifest.groupby("match_id")["clip_frames"].sum()
    assert abs(frames[parts[0]].sum() - frames[parts[1]].sum()) <= 200
    assert share_of_matches(manifest, 1, 1) == ["A", "B", "C", "D"]
