from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from badminton_analyzer.strokes.rallies import clip_name, rally_windows, section_arg, shift_to_clip
from badminton_analyzer.strokes.store import load_match, merge_matches, save_match
from badminton_analyzer.strokes.table import TABLE_COLUMNS


def raw(rows):  # rows: (set, rally, frame_num, time) for one match annotated at 25 fps
    return pd.DataFrame([{"match_id": "M", "set_id": s, "rally": r, "ball_round": i, "frame_num": f, "time": t}
                         for i, (s, r, f, t) in enumerate(rows, start=1)])


def test_rally_windows_cover_first_to_last_hit_with_margin():
    w = rally_windows(raw([("set1", 1, 250, "0:00:10"), ("set1", 1, 500, "0:00:20"), ("set1", 2, 1500, "0:01:00"),
                           ("set1", 2, 1525, "0:01:01")]), margin_s=1.0)
    assert w[["set_id", "rally"]].values.tolist() == [["set1", 1], ["set1", 2]]
    assert w["start_s"].tolist() == [9.0, 59.0] and w["end_s"].tolist() == [21.0, 62.0]
    assert (w["ann_fps"] == 25).all()


def test_section_and_clip_names_are_stable():
    assert section_arg(9.0, 21.5) == "*9.000-21.500"
    assert clip_name(9.0) == "00009.000.mp4" and clip_name(3725.25) == "03725.250.mp4"


def test_shift_to_clip_maps_frames_into_the_clip():
    table = pd.DataFrame([{c: None for c in TABLE_COLUMNS} | {"frame_num": 500, "ann_fps": 25}])
    assert shift_to_clip(table, start_s=9.0)["frame_num"].iloc[0] == pytest.approx(275.0)  # 20 s - 9 s at 25 fps


def test_merge_matches_concatenates_parts_without_reencoding(tmp_path):
    def part(name, ids, value):
        t = pd.DataFrame([{c: None for c in TABLE_COLUMNS} | {"stroke_id": i} for i in ids], columns=TABLE_COLUMNS)
        kp = np.full((len(ids), 32, 17, 3), value, np.float32)
        save_match(tmp_path / name, t, kp, np.zeros((len(ids), 32, 4)),
                   [[np.full((128, 128, 3), value * 50, np.uint8)] * 16 for _ in ids])
        return tmp_path / name
    merged = merge_matches([part("a", ["s1", "s2"], 1), part("b", ["s3"], 2)], tmp_path / "M")
    t, kp, boxes, clip = load_match(merged)
    assert t["stroke_id"].tolist() == ["s1", "s2", "s3"] and kp.shape[0] == 3 and kp[2, 0, 0, 0] == 2
    assert abs(int(clip(2).mean()) - 100) <= 2 and abs(int(clip(0).mean()) - 50) <= 2


def manifest(*files):
    return pd.DataFrame([{"match_id": f.split("/")[0], "file": f, "status": "ok"} for f in files])


def test_resolve_clip_paths_with_match_folders_kept(tmp_path):
    from badminton_analyzer.strokes.rallies import resolve_clip_paths
    for f in ("A/00010.000.mp4", "B/00010.000.mp4"):
        (tmp_path / "ds" / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "ds" / f).write_bytes(b"x")
    out = resolve_clip_paths(manifest("A/00010.000.mp4", "B/00010.000.mp4"), [tmp_path / "ds"])
    assert [Path(p).relative_to(tmp_path).as_posix() for p in out["file"]] == ["ds/A/00010.000.mp4", "ds/B/00010.000.mp4"]


def test_resolve_clip_paths_under_an_extra_folder_level(tmp_path):
    from badminton_analyzer.strokes.rallies import resolve_clip_paths
    clip = tmp_path / "input" / "rallies" / "A" / "00010.000.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"x")
    out = resolve_clip_paths(manifest("A/00010.000.mp4"), [tmp_path / "input"])
    assert Path(out["file"].iloc[0]) == clip


def test_resolve_clip_paths_marks_missing_clips(tmp_path):
    from badminton_analyzer.strokes.rallies import resolve_clip_paths
    out = resolve_clip_paths(manifest("A/00010.000.mp4"), [tmp_path])
    assert out["status"].iloc[0] == "missing"


def test_download_order_puts_test_then_val_first():
    from badminton_analyzer.strokes.rallies import download_order
    splits = {"train": ["T2", "T1"], "val": ["V1"], "test": ["X2", "X1"]}
    assert download_order(splits) == ["X1", "X2", "V1", "T1", "T2"]


def test_bot_block_is_recognised():
    from badminton_analyzer.strokes.rallies import is_bot_block
    assert is_bot_block("ERROR: [youtube] j7_cjmJDYNU: Sign in to confirm you’re not a bot. This helps")
    assert is_bot_block("ERROR: [youtube] x: Sign in to confirm you're not a bot.")
    assert not is_bot_block("ERROR: [youtube] x: Video unavailable")
