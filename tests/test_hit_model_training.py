import numpy as np

from badminton_analyzer.hitmodel.features import track_from_frames
from badminton_analyzer.hitmodel.model import HitModelParams, save_model
from badminton_analyzer.hitmodel.train import Rally, augment, cut, fit, target
from badminton_analyzer.hits import find_hits
from tests.helpers import build_frames, polyline

NEAR, FAR = (600, 450, 680, 610), (610, 150, 670, 270)


def rally(gap: int, start: int = 5, n_hits: int = 5) -> tuple:
    at = [start + gap * i for i in range(n_hits)]
    path = polyline([(f, (640 + 5 * i, 200 if i % 2 == 0 else 470)) for i, f in enumerate(at)] + [(at[-1] + gap, (640, 335))])
    frames = build_frames(at[-1] + gap + 1, path, NEAR, FAR)
    return frames, Rally("m", track_from_frames(frames, 30.0, 720), at, ["far" if i % 2 == 0 else "near" for i in range(n_hits)])


def test_target_marks_each_hit_for_its_player_and_skips_hits_without_one():
    _, r = rally(20)
    y, weight = target(Rally(r.match_id, r.track, [25, 60], ["near", "?"]))
    assert y[0].argmax() == 25 and y[0, 25] == 1 and y[1].max() == 0
    assert weight[60] == 0 and weight[25] == 1


def test_cutting_a_clip_moves_its_hits_along():
    _, r = rally(20)
    c = cut(r, 30, 80)
    assert c.hits == [15, 35] and c.sides == ["far", "near"] and len(c.track.visible) == 50
    assert np.array_equal(c.track.shuttle[0], r.track.shuttle[30])


def test_changed_copies_keep_the_moments_right_and_leave_the_original_alone():
    _, r = rally(20)
    before = r.track.shuttle.copy(), r.track.visible.copy()
    for seed in range(30):
        a = augment(r, np.random.default_rng(seed))
        assert all(0 <= h < len(a.track.visible) for h in a.hits) and len(a.hits) == len(a.sides)
        for h, s in zip(a.hits, a.sides):  # the far player's hits are still the high points of the path
            assert (a.track.shuttle[h, 1] < 0.45) == (s == "far")
    assert np.array_equal(before[0], r.track.shuttle, equal_nan=True) and np.array_equal(before[1], r.track.visible)


def test_a_trained_model_finds_the_hits_of_a_rally_it_has_not_seen(tmp_path):
    train = [rally(gap, start)[1] for gap in (16, 18, 20, 24, 26, 28) for start in (3, 8, 14, 21)]
    save_model(fit(train, epochs=25, batch=6, seed=0, device="cpu"), tmp_path / "m.pt", note="test")
    frames, r = rally(22, 10)
    hits = find_hits(frames, 30.0, 720, HitModelParams(weights=str(tmp_path / "m.pt")))
    middle = [(f, h) for f, h in zip(hits["hit_frame"], hits["hitter"]) if 20 < f < 110]
    assert [h for _, h in middle] == r.sides[1:] and all(abs(f - t) <= 2 for (f, _), t in zip(middle, r.hits[1:]))
