from badminton_analyzer.hits import HitParams, detect_hits
from badminton_analyzer.pipeline import load_pipeline_config
from tests.helpers import CONFIG, build_frames, polyline

NEAR, FAR = (600, 450, 680, 610), (610, 150, 670, 270)


def hits_of(shuttle, n, fps=30.0, near=NEAR, far=FAR, **params):
    h = detect_hits(build_frames(n, shuttle, near, far), fps, 720, HitParams(**params))
    return list(zip(h["hit_frame"], h["hitter"]))


def test_serve_and_return_detected():
    got = hits_of(polyline([(0, (640, 200)), (30, (640, 470)), (60, (640, 200))]), 61)
    assert got[0] == (0, "far") and got[1][1] == "near" and abs(got[1][0] - 30) <= 1 and len(got) == 2


def test_turn_far_from_players_is_ignored():
    shuttle = polyline([(0, (640, 200)), (30, (640, 470)), (60, (640, 200))])
    assert hits_of(shuttle, 61, near=(100, 450, 180, 610), far=(100, 150, 180, 270)) == []


def test_all_invisible_returns_empty_table():
    h = detect_hits(build_frames(30, None, NEAR, FAR), 30.0, 720, HitParams())
    assert h.empty and list(h.columns) == ["hit_frame", "hitter"]


def test_no_hit_inferred_across_tracking_gap():
    down = polyline([(0, (640, 200)), (30, (640, 470))])
    up = polyline([(51, (640, 470)), (80, (640, 200))])
    assert hits_of({**down, **up}, 81) == [(0, "far")]


def test_same_hitter_twice_keeps_sharper_turn():
    shuttle = polyline([(0, (640, 200)), (30, (640, 470)), (42, (660, 430)), (54, (640, 470)), (84, (640, 200))])
    got = hits_of(shuttle, 85)
    assert got[0] == (0, "far") and len(got) == 2 and got[1][1] == "near" and abs(got[1][0] - 42) <= 1


def test_same_hitter_far_apart_keeps_both():
    # A missed opponent hit must not make every later hit by this player collapse into one.
    shuttle = polyline([(0, (640, 200)), (30, (640, 470)), (50, (660, 420)), (70, (640, 470)), (100, (640, 200))])
    near = [frame for frame, hitter in hits_of(shuttle, 101) if hitter == "near"]
    assert len(near) == 3 and all(abs(a - b) <= 1 for a, b in zip(near, [30, 50, 70]))


def test_thresholds_scale_with_fps():
    got = hits_of(polyline([(0, (640, 200)), (60, (640, 470)), (120, (640, 200))]), 121, fps=60.0)
    assert len(got) == 2 and abs(got[1][0] - 60) <= 2


def test_a_smash_is_found_by_its_jump_in_speed():
    # The shuttle falls slowly onto the far player's racket and goes on down four times as fast: hardly any turn.
    path = polyline([(0, (640, 10)), (15, (642, 150)), (24, (560, 480)), (54, (600, 200))])
    got = hits_of(path, 55, near=(520, 450, 600, 610))
    assert [h for _, h in got] == ["far", "near"] and abs(got[0][0] - 15) <= 2
    assert [h for _, h in hits_of(path, 55, near=(520, 450, 600, 610), jump_ratio=float("inf"))] == ["near"]


def test_a_hit_is_found_across_a_short_tracking_gap():
    # Blurred right after the hit, the shuttle is lost for a third of a second and comes back going the other way.
    down = polyline([(0, (640, 200)), (30, (640, 470))])
    up = polyline([(40, (640, 380)), (60, (640, 200))])
    got = hits_of({**down, **up}, 61)
    assert [h for _, h in got] == ["far", "near"] and abs(got[1][0] - 30) <= 2
    assert hits_of({**down, **up}, 61, max_gap_s=0.1) == [(0, "far")]


def test_the_config_file_uses_the_tuned_settings():
    assert load_pipeline_config(CONFIG).hits == HitParams()


def test_a_shuttle_that_slows_down_or_speeds_up_slowly_is_not_hit():
    slowing = polyline([(0, (640, 40)), (15, (642, 260)), (45, (646, 380))])
    falling = {i: (640, 40 + 0.35 * i * i) for i in range(31)}  # gravity alone
    for path in (slowing, falling):
        assert hits_of(path, 46) == hits_of(path, 46, jump_ratio=float("inf"))


def test_a_jump_in_speed_away_from_both_players_is_not_a_hit():
    path = polyline([(0, (640, 10)), (15, (642, 150)), (24, (560, 480))])
    assert hits_of(path, 25, near=(100, 450, 180, 610), far=(100, 150, 180, 270)) == []
