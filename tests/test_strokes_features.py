import numpy as np
import pytest

from badminton_analyzer.strokes.features import crop_square, flip_pose, normalize_pose


def test_crop_is_centred_and_square():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[300:340, 600:640] = 255
    out = crop_square(frame, np.array([600, 300, 640, 340.0]), scale=1.5, out_px=64)
    assert out.shape == (64, 64, 3) and out[32, 32].all() and not out[0, 0].any()


def test_crop_at_border_is_padded_not_shifted():
    frame = np.full((100, 100, 3), 200, np.uint8)
    out = crop_square(frame, np.array([0, 0, 20, 20.0]), scale=2.0, out_px=40)
    assert not out[0, 0].any() and out[39, 39].all()  # top-left lies outside the frame -> zeros


def test_normalize_pose_centres_on_hips_and_scales_by_height():
    k = np.zeros((1, 17, 3))
    k[0, :, 2] = 1
    k[0, 11, :2] = (90, 200)
    k[0, 12, :2] = (110, 200)
    k[0, 0, :2] = (100, 100)
    f = normalize_pose(k, np.array([[50, 50, 150, 250.0]]))
    assert f[0, 0, :2].tolist() == [0.0, -0.5] and f[0, 0, 2] == 1.0


def test_missing_frames_become_zeros():
    k = np.full((2, 17, 3), np.nan)
    b = np.full((2, 4), np.nan)
    assert not normalize_pose(k, b).any()


def test_flip_swaps_left_right_and_mirrors_x():
    f = np.zeros((1, 17, 3), np.float32)
    f[0, 5, 0] = 0.3
    f[0, 6, 0] = -0.2
    g = flip_pose(f)
    assert g[0, 5, 0] == pytest.approx(0.2) and g[0, 6, 0] == pytest.approx(-0.3)
