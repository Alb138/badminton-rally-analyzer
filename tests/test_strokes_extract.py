import numpy as np
import pandas as pd

from badminton_analyzer.data.shuttleset import MERGED_CLASSES
from badminton_analyzer.pose import PersonDetection
from badminton_analyzer.strokes.extract import extract_match
from badminton_analyzer.strokes.store import load_match, save_match
from badminton_analyzer.strokes.table import TABLE_COLUMNS
from tests.helpers import make_video


def det(foot, conf=0.9):
    fx, fy = foot
    kpts = np.zeros((17, 3))
    kpts[:, :2] = (fx, fy - 80)
    kpts[:, 2] = 0.9
    kpts[15] = [fx - 10, fy, 0.9]
    kpts[16] = [fx + 10, fy, 0.9]
    return PersonDetection(np.array([fx - 30, fy - 160, fx + 30, fy], dtype=float), kpts, conf)


class FakeTwoPeople:
    """The labelled hitter at (640, 600) and an umpire at (100, 400) in every frame."""

    def detect(self, frame):
        return [det((100, 400), 0.95), det((640, 600))]


def stroke_rows(rows):  # rows: (frame_num at 25 fps, player_x, player_y)
    return pd.DataFrame([{"stroke_id": f"M|set1|1|{i}", "match_id": "M", "set_id": "set1", "rally": 1,
                          "ball_round": i, "frame_num": f, "ann_fps": 25, "shot_class": "smash",
                          "label": MERGED_CLASSES.index("smash"), "player": "A", "player_x": x, "player_y": y}
                         for i, (f, x, y) in enumerate(rows, start=1)], columns=TABLE_COLUMNS)


def test_extract_keeps_strokes_with_hitter_and_counts_drops(tmp_path):
    video = make_video(tmp_path / "match clip.mp4", n_frames=60, size=(1280, 720), fps=25.0)
    table = stroke_rows([(30, 640, 600), (40, np.nan, np.nan), (100, 640, 600)])
    counts = extract_match(video, table, FakeTwoPeople(), tmp_path / "out" / "M")
    assert counts == {"kept": 1, "no_location": 1, "no_hitter": 0, "short_video": 1}
    t, kp, boxes, clip = load_match(tmp_path / "out" / "M")
    assert t["stroke_id"].tolist() == ["M|set1|1|1"]
    assert kp.shape == (1, 32, 17, 3) and boxes.shape == (1, 32, 4)
    assert clip(0).shape == (16, 128, 128, 3)
    assert abs(float(boxes[0, 16, 3]) - 600) < 1  # the hitter, not the umpire (foot y 400)


def test_no_hitter_near_the_labelled_location_is_counted(tmp_path):
    video = make_video(tmp_path / "v.mp4", n_frames=60, size=(1280, 720), fps=25.0)
    counts = extract_match(video, stroke_rows([(30, 1200, 100)]), FakeTwoPeople(), tmp_path / "M")
    assert counts == {"kept": 0, "no_location": 0, "no_hitter": 1, "short_video": 0}


def test_window_past_the_end_repeats_last_frame(tmp_path):
    video = make_video(tmp_path / "v.mp4", n_frames=60, size=(1280, 720), fps=25.0)
    assert extract_match(video, stroke_rows([(58, 640, 600)]), FakeTwoPeople(), tmp_path / "M")["kept"] == 1


def test_store_roundtrip_without_pickle(tmp_path):
    table = stroke_rows([(30, 640, 600)])
    kp = np.random.default_rng(0).random((1, 32, 17, 3)).astype(np.float32)
    boxes = np.random.default_rng(1).random((1, 32, 4)).astype(np.float32)
    clips = [[np.full((128, 128, 3), 100 + i, np.uint8) for i in range(16)]]
    save_match(tmp_path / "M", table, kp, boxes, clips)
    np.load(tmp_path / "M.npz", allow_pickle=False)  # no object arrays
    t, kp2, boxes2, clip = load_match(tmp_path / "M")
    assert t["stroke_id"].tolist() == table["stroke_id"].tolist()
    assert np.allclose(kp2, kp, atol=1e-2) and np.allclose(boxes2, boxes, atol=1e-2)
    assert abs(int(clip(0)[3].mean()) - 103) <= 2  # JPEG is lossy, but close


def test_extract_from_clips_shifts_labels_and_merges_per_match(tmp_path):
    from badminton_analyzer.strokes.extract import extract_from_clips
    clips = tmp_path / "clips"
    for start in ("00010.000.mp4", "00050.000.mp4"):
        make_video(clips / "M" / start, n_frames=60, size=(1280, 720), fps=25.0)
    manifest = pd.DataFrame([
        {"match_id": "M", "set_id": "set1", "rally": 1, "start_s": 10.0, "file": "M/00010.000.mp4", "status": "ok"},
        {"match_id": "M", "set_id": "set1", "rally": 2, "start_s": 50.0, "file": "M/00050.000.mp4", "status": "ok"},
        {"match_id": "M", "set_id": "set1", "rally": 3, "start_s": 90.0, "file": "M/00090.000.mp4", "status": "missing"},
    ])
    table = stroke_rows([(280, 640, 600), (1280, 640, 600), (2280, 640, 600)])  # 1.2 s into rallies 1, 2, 3
    table["rally"] = [1, 2, 3]
    report = extract_from_clips(manifest, clips, table, FakeTwoPeople(), tmp_path / "strokes")
    row = report.set_index("match_id").loc["M"]
    assert (row["kept"], row["rallies"], row["rallies_missing"]) == (2, 3, 1)
    t, kp, boxes, clip = load_match(tmp_path / "strokes" / "M")
    assert t["stroke_id"].tolist() == ["M|set1|1|1", "M|set1|1|2"] and kp.shape[0] == 2
    assert not list((tmp_path / "strokes").glob("_parts*"))  # per-rally temp files are cleaned up


class FakeHalfSize:
    """The same scene in a 640x360 video: hitter at (320, 300), umpire at (50, 200)."""

    def detect(self, frame):
        return [det((50, 200), 0.95), det((320, 300))]


def test_labelled_locations_are_scaled_to_the_video_size(tmp_path):
    # ShuttleSet locations are pixels of a 1280x720 frame; a smaller download must still find the hitter.
    video = make_video(tmp_path / "small.mp4", n_frames=60, size=(640, 360), fps=25.0)
    counts = extract_match(video, stroke_rows([(30, 640, 600)]), FakeHalfSize(), tmp_path / "out" / "M")
    assert counts["kept"] == 1
    _, _, boxes, _ = load_match(tmp_path / "out" / "M")
    assert np.allclose(boxes[0, 16], [290, 140, 350, 300])  # the hitter's box, not the umpire's
