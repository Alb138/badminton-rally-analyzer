"""Naming shots from how the shuttle and both players move around the hit."""
import numpy as np
import pandas as pd
import pytest

from badminton_analyzer.data.shuttleset import MERGED_CLASSES
from badminton_analyzer.hitmodel.features import track_from_frames
from badminton_analyzer.hitmodel.train import Rally, _mirrored, cut
from badminton_analyzer.shotmodels.classifier import make_shot_classifier
from badminton_analyzer.shotmodels.path_model import N_CHANNELS, WINDOW, name_shots, save_model, shot_windows
from badminton_analyzer.shotmodels.path_train import fit, stroke_table
from tests.helpers import build_frames, make_video, polyline

NEAR, FAR = (600, 450, 680, 610), (610, 150, 670, 270)


def frames_with_court(n, shuttle):
    f = build_frames(n, shuttle, NEAR, FAR)
    f["near_court_x"], f["near_court_y"], f["far_court_x"], f["far_court_y"] = 2.05, 10.0, 4.05, 3.4
    return f


def one_shot(kind: str, wobble: float = 0.0):
    """The far player's shot sails high over the court (clear) or drops steeply (smash)."""
    after = [(50, (640, 60)), (75, (640, 470))] if kind == "clear" else [(42, (640 + wobble, 520)), (75, (640 + wobble, 520))]
    frames = frames_with_court(76, polyline([(0, (640 + wobble, 480)), (30, (640, 180 + wobble))] + after))
    return Rally("m", track_from_frames(frames, 30.0, 720), [30], ["far"], [(f"m|set1|1|{wobble}", kind)])


def test_windows_put_the_hitter_first_and_measure_the_court_from_the_net():
    t = track_from_frames(frames_with_court(100, polyline([(0, (640, 200)), (99, (640, 470))])), 30.0, 720)
    near, far = shot_windows(t, [(50, "near"), (50, "far")])
    assert near.shape == (N_CHANNELS, WINDOW) and np.isfinite(near).all()
    assert np.array_equal(near[:14], far[:14])  # the shuttle's own movement is the same for both
    assert np.array_equal(near[14:31], far[31:48]) and np.array_equal(near[31:48], far[14:31])
    assert np.allclose(near[48:52, 24], [-1 / 3.05, 3.3 / 6.7, 1 / 3.05, 3.3 / 6.7], atol=1e-5)
    assert np.allclose(far[48:52, 24], [1 / 3.05, 3.3 / 6.7, -1 / 3.05, 3.3 / 6.7], atol=1e-5)


def test_windows_past_the_ends_of_a_clip_are_empty_not_repeated():
    t = track_from_frames(frames_with_court(40, polyline([(0, (640, 200)), (39, (640, 470))])), 30.0, 720)
    w = shot_windows(t, [(2, "near")])[0]
    assert not w[:-1, :22].any() and w[:, 24].any() and not w[:-1, -5:].any()
    assert shot_windows(t, []).shape == (0, N_CHANNELS, WINDOW)


def test_cutting_and_mirroring_keep_shots_and_court_positions_right():
    t = track_from_frames(frames_with_court(100, polyline([(0, (640, 200)), (99, (640, 470))])), 30.0, 720)
    r = Rally("m", t, [10, 50], ["far", "near"], [("a", "serve"), ("b", "net")])
    c = cut(r, 30, 90)
    assert c.hits == [20] and c.strokes == [("b", "net")] and len(c.track.court) == 60
    assert np.allclose(_mirrored(t).court[0], [[4.05, 10.0], [2.05, 3.4]])


def test_stroke_table_skips_unknown_shot_types():
    raw = pd.DataFrame({"match_id": "m", "set_id": "set1", "rally": 1, "ball_round": [2, 1, 3], "frame_num": [20, 10, 30],
                        "type": ["殺球", "發短球", "未知球種"]})
    table = stroke_table(raw, {"殺球": "smash", "發短球": "serve", "未知球種": "_exclude"})
    assert table[("m", "set1", 1)] == [("m|set1|1|1", "serve"), ("m|set1|1|2", "smash"), ("m|set1|1|3", "_exclude")]


def test_a_trained_model_names_shots_it_has_not_seen_and_plugs_into_the_pipeline(tmp_path):
    train = [one_shot(k, w) for k in ("clear", "smash") for w in np.linspace(-40, 40, 24)]
    net = fit(train, epochs=12, batch=8, seed=0, device="cpu")
    new = [one_shot("smash", 7.0), one_shot("clear", 7.0)]
    assert [name_shots(net, r.track, [(30, "far")])[0] for r in new] == ["smash", "clear"]

    save_model(net, tmp_path / "m.pt", note="test")
    namer = make_shot_classifier({"kind": "paths", "weights": str(tmp_path / "m.pt")})
    video = make_video(tmp_path / "rally.mp4", n_frames=76, size=(1280, 720))
    frames = frames_with_court(76, polyline([(0, (640, 480)), (30, (640, 180)), (42, (640, 520)), (75, (640, 520))]))
    assert namer.classify(video, frames, pd.DataFrame({"hit_frame": [30], "hitter": ["far"]})) == ["smash"]
    assert namer.classify(video, frames, pd.DataFrame({"hit_frame": [], "hitter": []})) == []
    # Without a shuttle around the hit there is nothing to name the shot from.
    assert namer.classify(video, build_frames(76, None, NEAR, FAR), pd.DataFrame({"hit_frame": [30], "hitter": ["far"]})) == ["unknown"]


def test_wrong_or_missing_weights_are_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="nowhere.pt"):
        make_shot_classifier({"kind": "paths", "weights": "nowhere.pt"})
    from badminton_analyzer.hitmodel.model import WEIGHTS
    with pytest.raises(ValueError, match="shot"):
        make_shot_classifier({"kind": "paths", "weights": str(WEIGHTS)})


def test_shot_names_are_the_ones_the_rest_of_the_project_uses():
    from badminton_analyzer.shotmodels.path_model import PathNet
    import torch
    assert PathNet()(torch.zeros(2, N_CHANNELS, WINDOW)).shape == (2, len(MERGED_CLASSES))
