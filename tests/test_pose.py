import numpy as np

from badminton_analyzer.court import calibrate
from badminton_analyzer.pipeline import load_pipeline_config
from badminton_analyzer.pose import (
    PersonDetection, YoloPoseEstimator, assign_players, extract_players, foot_point,
)
from tests.helpers import CLICKS_160, CLICKS_720, CONFIG, make_video

CAL = calibrate(CLICKS_720)


def det(foot, conf, ankle_conf=0.9):
    fx, fy = foot
    kpts = np.zeros((17, 3))
    kpts[15] = [fx - 10, fy, ankle_conf]
    kpts[16] = [fx + 10, fy, ankle_conf]
    return PersonDetection(np.array([fx - 30, fy - 160, fx + 30, fy], dtype=float), kpts, conf)


def foot(d):
    return tuple(int(v) for v in np.round(foot_point(d)))


def test_assigns_near_far_and_drops_umpire():
    out = assign_players([det((640, 600), .9), det((640, 260), .8), det((60, 420), .95)], CAL, 0.75, 2.0)
    assert foot(out["near"]) == (640, 600) and foot(out["far"]) == (640, 260)


def test_keeps_most_confident_per_half():
    out = assign_players([det((600, 600), .5), det((700, 600), .9)], CAL, 0.75, 2.0)
    assert foot(out["near"]) == (700, 600) and out["far"] is None


def test_foot_point_falls_back_to_bbox_bottom():
    d = det((640, 600), .9, ankle_conf=0.1)
    np.testing.assert_allclose(foot_point(d), [(d.bbox[0] + d.bbox[2]) / 2, d.bbox[3]])


def test_extract_players_fills_every_frame(tmp_path):
    class NearOnly:
        sizes = []

        def detect_batch(self, frames):
            self.sizes.append(len(frames))
            return [[det((80, 86), .9)] for _ in frames]

    df = extract_players(make_video(tmp_path / "v.mp4", n_frames=10), NearOnly(), calibrate(CLICKS_160), 0.75, 2.0)
    assert len(df) == 10 and df["near_detected"].all() and not df["far_detected"].any()
    assert df["far_court_x"].isna().all() and (df["near_court_y"] > 6.70).all()
    assert NearOnly.sizes == [8, 2]  # in batches: much faster on a GPU, and every frame once


def test_extract_players_on_an_empty_batch_edge(tmp_path):
    class Nobody:
        def detect_batch(self, frames):
            return [[] for _ in frames]

    df = extract_players(make_video(tmp_path / "v.mp4", n_frames=8), Nobody(), calibrate(CLICKS_160), 0.75, 2.0)
    assert len(df) == 8 and not df["near_detected"].any()


def test_the_pipeline_looks_for_players_at_full_size_and_stroke_extraction_does_not(monkeypatch):
    # At the default 640 px the far player is often too small to find. The shot models were trained on crops
    # extracted at 640, so the default has to stay.
    import ultralytics

    asked = []

    class FakeYolo:
        def __init__(self, weights):
            pass

        def predict(self, frames, **kwargs):
            asked.append(kwargs)
            return []

    monkeypatch.setattr(ultralytics, "YOLO", FakeYolo)
    frame = np.zeros((90, 160, 3), np.uint8)
    YoloPoseEstimator.from_config(load_pipeline_config(CONFIG).pose).detect_batch([frame])
    YoloPoseEstimator("w.pt").detect_batch([frame])
    assert [a["imgsz"] for a in asked] == [1280, 640]
