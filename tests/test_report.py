import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from badminton_analyzer.report import build_figure, draw_report, player_lines, shot_summary, stagger
from badminton_analyzer.schema import empty_shots_table
from badminton_analyzer.shots import build_shots_table
from badminton_analyzer.stats import rally_stats
from tests.helpers import build_frames

FPS = 30.0


def rally(n=150, near=True, far=True):
    f = build_frames(n)
    for pid, seen, y0, y1 in (("near", near, 8.0, 12.0), ("far", far, 2.0, 5.0)):
        if seen:
            f[f"{pid}_detected"] = True
            f[f"{pid}_court_x"] = 3.0
            f[f"{pid}_court_y"] = np.linspace(y0, y1, n)
    return f


def shots_of(frames, hits, types):
    return build_shots_table(frames, pd.DataFrame({"hit_frame": [h for h, _ in hits], "hitter": [p for _, p in hits]}),
                             types)


def texts(fig):
    return [t.get_text() for t in fig.findobj(lambda a: hasattr(a, "get_text")) if t.get_text()]


def test_a_well_seen_player_gets_a_plain_distance():
    assert player_lines({"distance_m": 30.783, "detected_frac": 0.984}) == [
        "About 31 m covered", "Seen in 98% of frames"]


def test_a_partly_seen_player_is_told_the_distance_is_probably_too_low():
    lines = player_lines({"distance_m": 24.903, "detected_frac": 0.859})
    assert lines == ["About 25 m covered, probably too low", "Seen in 86% of frames"]


def test_a_player_never_seen_has_no_distance():
    assert player_lines({"distance_m": 0.0, "detected_frac": 0.0}) == ["Not seen in this clip"]


def test_a_player_barely_seen_has_no_distance():
    assert player_lines({"distance_m": 0.0, "detected_frac": 0.004}) == ["Barely seen in this clip"]


def test_shot_summary_counts_found_shots_and_never_invents_a_type():
    assert shot_summary({"net": 4, "push_rush": 1, "serve": 1}) == "4 net, 1 push/rush, 1 serve"
    assert shot_summary({"unknown": 6}) == "6 of unknown type"
    assert shot_summary({}) == "none"


def test_close_labels_go_to_different_levels():
    starts, widths = [0.0, 0.5, 1.0, 5.0], [2.0, 2.0, 2.0, 2.0]
    levels = stagger(starts, widths)
    assert levels == [0, 1, 2, 0]
    for i in range(4):
        for j in range(i):
            overlap = starts[i] < starts[j] + widths[j] and starts[j] < starts[i] + widths[i]
            assert not (overlap and levels[i] == levels[j])


def test_report_says_found_shots_and_what_is_usually_missed():
    f = rally()
    s = shots_of(f, [(10, "near"), (40, "far"), (70, "near")], ["serve", "net", "smash"])
    fig = build_figure(f, s, rally_stats(f, s, FPS))
    said = " ".join(texts(fig))
    assert "5.0 s" in said and "3 shots found" in said
    assert "Near player" in said and "Far player" in said
    # the shares of shots the pipeline finds on the test matches: all, near and far
    assert "97%" in said and "99%" in said and "98%" in said and "1 in 8 shot" in said
    assert "0.49 m" in said and "0.84 m" in said  # typical position errors, near and far
    assert "too far back" in said  # the far player's error leans one way
    assert "wrong" in said  # shot names can be wrong too
    assert {"serve", "net", "smash"} <= set(texts(fig))


def test_maps_match_the_video():
    f = rally()
    fig = build_figure(f, empty_shots_table(), rally_stats(f, empty_shots_table(), FPS))
    near, far = fig.axes[:2]
    assert near.get_ylim()[0] > near.get_ylim()[1]  # y grows downwards, towards the camera
    assert near.get_ylim()[0] >= 13.4 + 2.0 and far.get_ylim()[1] <= -2.0  # room for a player behind the back line


@pytest.mark.parametrize("near,far,types", [(True, False, ["serve"]), (False, False, []), (True, True, ["unknown"] * 8)])
def test_report_is_drawn_whatever_is_missing(tmp_path, near, far, types):
    f = rally(near=near, far=far)
    s = shots_of(f, [(10 + 4 * i, "near") for i in range(len(types))], types) if types else empty_shots_table()
    open_before = len(plt.get_fignums())
    out = draw_report(f, s, rally_stats(f, s, FPS), tmp_path / "deep" / "report.png")
    assert iio.imread(out).shape[0] > 500
    assert len(plt.get_fignums()) == open_before  # the app draws from worker threads: no shared figure state


def test_no_shots_is_said_on_the_timeline():
    f = rally()
    said = texts(build_figure(f, empty_shots_table(), rally_stats(f, empty_shots_table(), FPS)))
    assert "No shots found" in said


def test_an_empty_clip_still_gives_a_report(tmp_path):
    f = build_frames(0)
    out = draw_report(f, empty_shots_table(), rally_stats(f, empty_shots_table(), FPS), tmp_path / "report.png")
    assert out.exists()


def test_players_keep_their_colours_from_the_video():
    # The video draws the near player in orange and the far one in blue.
    import colorsys

    from matplotlib.colors import to_rgb

    from badminton_analyzer.render import PLAYER_COLORS
    from badminton_analyzer.report import PLAYER_COLOUR
    for pid in ("near", "far"):
        b, g, r = PLAYER_COLORS[pid]
        video = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)[0]
        report = colorsys.rgb_to_hsv(*to_rgb(PLAYER_COLOUR[pid]))[0]
        assert abs(video - report) < 0.08, pid
