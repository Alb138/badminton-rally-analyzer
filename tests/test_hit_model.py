import dataclasses

import numpy as np
import pandas as pd
import pytest

from badminton_analyzer.hitmodel.features import N_FEATURES, features, track_from_frames
from badminton_analyzer.hitmodel.model import HitModelParams, peaks
from badminton_analyzer.hits import HitParams, detect_hits, find_hits
from badminton_analyzer.pipeline import load_pipeline_config
from tests.helpers import CONFIG, build_frames, polyline

NEAR, FAR = (600, 450, 680, 610), (610, 150, 670, 270)
PATH = polyline([(0, (640, 200)), (30, (640, 470)), (60, (640, 200))])


def test_features_do_not_depend_on_resolution_or_on_where_the_court_is_in_the_picture():
    frames = build_frames(61, PATH, NEAR, FAR)
    x = features(track_from_frames(frames, 30.0, 720))
    assert x.shape == (N_FEATURES, 61) and np.isfinite(x).all()

    def moved(scale, dx):
        f = frames.copy()
        for c in f.columns:
            if c.endswith(("_x", "_x1", "_x2")) and "court" not in c:
                f[c] = f[c] * scale + dx
            elif c.endswith(("_y", "_y1", "_y2")) and "court" not in c:
                f[c] = f[c] * scale
        return f
    assert np.allclose(features(track_from_frames(moved(1.5, 0), 30.0, 1080)), x, atol=1e-4)
    assert np.allclose(features(track_from_frames(moved(1.0, 90), 30.0, 720)), x, atol=1e-4)


def test_short_gaps_in_the_path_are_bridged_and_long_ones_are_not():
    seen = {f: p for f, p in PATH.items() if not 10 <= f < 15 and not 35 <= f < 55}
    x = features(track_from_frames(build_frames(61, seen, NEAR, FAR), 30.0, 720))
    assert x[0, 12] == 0 and x[1, 12] == 1  # not seen, but its place is known
    assert x[1, 45] == 0


def test_a_60_fps_clip_is_read_at_the_speed_the_model_was_trained_on():
    twice = polyline([(0, (640, 200)), (60, (640, 470)), (120, (640, 200))])
    fast, usual = track_from_frames(build_frames(122, twice, NEAR, FAR), 60.0, 720), track_from_frames(build_frames(61, PATH, NEAR, FAR), 30.0, 720)
    assert fast.step == 2 and fast.fps == 30.0 and usual.step == 1
    assert np.allclose(features(fast)[:, :60], features(usual)[:, :60], atol=1e-4)


def test_peaks_keeps_the_surest_of_hits_too_close_together():
    p = np.zeros((2, 60))
    p[0, 10], p[1, 14], p[1, 40], p[0, 55] = 0.9, 0.6, 0.7, 0.2
    assert peaks(p, threshold=0.35, min_gap=8) == [(10, "near"), (40, "far")]


def test_a_player_cannot_hit_twice_in_one_swing():
    p = np.zeros((2, 60))
    p[1, 10], p[1, 22], p[0, 34], p[1, 46] = 0.6, 0.9, 0.7, 0.8
    assert peaks(p, threshold=0.35, min_gap=8) == [(10, "far"), (22, "far"), (34, "near"), (46, "far")]
    assert peaks(p, threshold=0.35, min_gap=8, same_player=15) == [(22, "far"), (34, "near"), (46, "far")]
    assert len(peaks(p, threshold=0.35, min_gap=8, same_player=11)) == 4


def test_find_hits_uses_the_rule_or_the_model_named_in_the_config():
    frames = build_frames(61, PATH, NEAR, FAR)
    pd.testing.assert_frame_equal(find_hits(frames, 30.0, 720, HitParams()), detect_hits(frames, 30.0, 720, HitParams()))
    params = load_pipeline_config(CONFIG).hits
    assert params == HitModelParams()  # the file and the defaults say the same
    hits = find_hits(frames, 30.0, 720, params)
    assert list(hits.columns) == ["hit_frame", "hitter"] and hits["hit_frame"].dtype == np.int64
    # Nothing reaches a threshold of 1; the table keeps its columns.
    none = find_hits(frames, 30.0, 720, dataclasses.replace(params, threshold=1.0))
    assert none.empty and list(none.columns) == ["hit_frame", "hitter"]


def test_a_clip_without_a_shuttle_or_shorter_than_a_second_is_no_problem():
    params = load_pipeline_config(CONFIG).hits
    for n in (1, 5, 40):
        assert len(find_hits(build_frames(n, None, None, None), 30.0, 720, params)) <= 1


def test_missing_weights_are_named():
    with pytest.raises(FileNotFoundError, match="nowhere.pt"):
        find_hits(build_frames(30, PATH, NEAR, FAR), 30.0, 720, HitModelParams(weights="nowhere.pt"))
