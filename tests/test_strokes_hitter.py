import numpy as np

from badminton_analyzer.pose import PersonDetection, foot_point
from badminton_analyzer.strokes.hitter import pick_hitter, track_hitter


def det(foot, conf=0.9):
    fx, fy = foot
    kpts = np.zeros((17, 3))
    kpts[15] = [fx - 10, fy, 0.9]
    kpts[16] = [fx + 10, fy, 0.9]
    return PersonDetection(np.array([fx - 30, fy - 160, fx + 30, fy], dtype=float), kpts, conf)


def test_pick_hitter_takes_nearest_to_labelled_location():
    near, umpire = det((640, 600)), det((100, 400), 0.95)
    assert pick_hitter([umpire, near], (650, 590)) is near


def test_pick_hitter_refuses_far_detections():
    assert pick_hitter([det((100, 400))], (650, 590)) is None


def test_track_follows_the_hitter_not_the_opponent():
    frames = [[det((600 + 5 * i, 600)), det((640, 260))] for i in range(5)]
    path = track_hitter(frames, 2, frames[2][0])
    assert [round(foot_point(d)[0]) for d in path] == [600, 605, 610, 615, 620]


def test_track_leaves_gap_when_hitter_missing():
    frames = [[det((600, 600))], [], [det((605, 600))]]
    path = track_hitter(frames, 0, frames[0][0])
    assert path[1] is None and path[2] is frames[2][0]
