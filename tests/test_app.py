import json
import os
import time
from dataclasses import replace
from pathlib import Path

import gradio as gr
import numpy as np
import pytest

from badminton_analyzer import app
from badminton_analyzer.app import (
    Limits, add_corner, analyze, check_clip, clean_regularly, clear_old, draw_corner_markers, frame_at,
    load_examples,
)
from badminton_analyzer.shots import UnknownShotClassifier
from badminton_analyzer.video_io import read_video_meta
from tests.helpers import CLICKS_160, CONFIG, FakePose, FakeTracker, make_video


def test_add_corner_caps_at_four():
    pts = []
    for xy in [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]:
        pts = add_corner(pts, xy)
    assert pts == [(1, 1), (2, 2), (3, 3), (4, 4)]


def test_draw_corner_markers_copies_input():
    img = np.zeros((90, 160, 3), np.uint8)
    out = draw_corner_markers(img, [(10, 10)])
    assert out.any() and not img.any()


def test_frame_at_returns_requested_frame(tmp_path):
    # Broadcast clips often open on a replay camera, so calibration must not be tied to frame 0.
    video = str(make_video(tmp_path / "v.mp4", n_frames=12))
    assert abs(int(frame_at(video, 10)[45, 80, 0]) - 70) <= 4  # make_video paints frame i with grey (i * 7)
    assert frame_at(video, 99).shape == (90, 160, 3)  # past the end -> last frame


def test_analyze_needs_four_corners(tmp_path):
    assert analyze(str(make_video(tmp_path / "a.mp4")), [(1, 1)], str(CONFIG), tmp_path) == (
        None, None, None, "Click all 4 court corners first (1/4)."
    )


def test_analyze_runs_pipeline(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "get_components", lambda cfg: (FakeTracker(), FakePose(), UnknownShotClassifier()))
    video_out, report, stats, status = analyze(str(make_video(tmp_path / "a b.mp4", n_frames=60)), CLICKS_160, str(CONFIG), tmp_path)
    assert Path(video_out).exists() and Path(report).name == "report.png" and Path(report).exists()
    assert stats["n_frames"] == 60 and status.startswith("Done") and "found" in status


def test_the_apps_label_does_not_cover_the_reports_title():
    demo = app.build_app(str(CONFIG))
    [report] = [b for b in demo.blocks.values() if getattr(b, "label", None) == "Annotated report"]
    assert report.show_label is False


def test_a_clip_within_the_limits_is_accepted(tmp_path):
    assert check_clip(str(make_video(tmp_path / "ok.mp4", n_frames=30)), Limits(max_frames=30, max_height=90)) is None


def test_a_clip_that_is_too_long_or_too_large_is_refused_with_the_reason(tmp_path):
    long = check_clip(str(make_video(tmp_path / "long.mp4", n_frames=31)), Limits(max_frames=30, max_height=90))
    assert "30 frames" in long and "Trim" in long
    large = check_clip(str(make_video(tmp_path / "large.mp4", n_frames=5)), Limits(max_frames=30, max_height=80))
    assert "160×90" in large and "80p" in large
    tall = make_video(tmp_path / "tall.mp4", n_frames=5, size=(90, 160))  # a phone held upright
    assert check_clip(str(tall), Limits(max_frames=30, max_height=90)) is None


def test_the_length_limit_holds_when_the_container_does_not_state_it(tmp_path, monkeypatch):
    video = make_video(tmp_path / "v.mp4", n_frames=40)
    real = app.read_video_meta
    monkeypatch.setattr(app, "read_video_meta", lambda p: replace(real(p), n_frames=0))
    assert "Trim" in check_clip(str(video), Limits(max_frames=30, max_height=90))


def test_a_file_that_is_not_a_video_is_refused(tmp_path):
    (tmp_path / "notes.mp4").write_text("not a video")
    assert "can't be read" in check_clip(str(tmp_path / "notes.mp4"), Limits())


def test_a_refused_clip_never_reaches_the_models(tmp_path):
    def detect(*args):
        raise AssertionError("the models were used")

    video = str(make_video(tmp_path / "v.mp4", n_frames=40))
    out = analyze(video, CLICKS_160, str(CONFIG), tmp_path, detect, Limits(max_frames=30))
    assert out[:3] == (None, None, None) and "Trim" in out[3]


def test_messages_meant_for_the_visitor_are_passed_on(tmp_path):
    # Such as used-up GPU time, which tests/test_shared_gpu.py covers with the library's own error types.
    def detect(*args):
        raise gr.Error("GPU quota exceeded")

    with pytest.raises(gr.Error, match="quota"):
        analyze(str(make_video(tmp_path / "v.mp4")), CLICKS_160, str(CONFIG), tmp_path, detect)


def test_two_visitors_at_the_same_moment_get_their_own_results(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "get_components", lambda cfg: (FakeTracker(), FakePose(), UnknownShotClassifier()))
    video = str(make_video(tmp_path / "video.mp4", n_frames=60))
    a, b = (analyze(video, CLICKS_160, str(CONFIG), tmp_path / "out") for _ in range(2))
    assert a[0] != b[0] and Path(a[0]).exists() and Path(b[0]).exists()


def test_clear_old_removes_only_old_results(tmp_path):
    for name in ("old", "new"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "annotated.mp4").write_text("x")
    long_ago = time.time() - 7200
    os.utime(tmp_path / "old", (long_ago, long_ago))
    clear_old(tmp_path, 3600)
    assert [p.name for p in tmp_path.iterdir()] == ["new"]
    clear_old(tmp_path / "missing", 3600)  # nothing analyzed yet


def test_old_results_go_even_when_nobody_visits(tmp_path):
    (tmp_path / "old").mkdir()
    os.utime(tmp_path / "old", (time.time() - 7200,) * 2)
    clean_regularly(tmp_path, max_age_s=3600, every_s=0.05)
    deadline = time.time() + 5
    while (tmp_path / "old").exists() and time.time() < deadline:
        time.sleep(0.05)
    assert not (tmp_path / "old").exists()


def make_examples(folder):
    for n_frames, name in ((5, "one"), (9, "two")):
        make_video(folder / name / "annotated.mp4", n_frames=n_frames)
        (folder / name / "report.png").write_bytes(b"png")
        (folder / name / "stats.json").write_text(json.dumps({"n_shots": len(name), "who": name}))
    (folder / "examples.json").write_text(json.dumps([{"id": "two", "title": "Second"}, {"id": "one", "title": "First"}]))
    return load_examples(folder)


def test_examples_keep_the_order_and_titles_of_their_list(tmp_path):
    examples = make_examples(tmp_path)
    assert [e.title for e in examples] == ["Second", "First"]
    assert examples[1].stats["who"] == "one" and Path(examples[1].video).exists()


def labels(demo):
    return {getattr(b, "label", None): b for b in demo.blocks.values()}


def test_the_page_opens_on_the_first_example(tmp_path):
    demo = app.build_app(str(CONFIG), examples=make_examples(tmp_path))
    found = labels(demo)
    assert "See an example" in found and "Analyze your own clip" in found
    assert found["Example"].value == "Second"
    assert read_video_meta(Path(found["Example rally"].value["path"])).n_frames == 9  # Gradio serves its own copy
    assert found["Example stats"].value["who"] == "two"


def test_without_examples_there_are_no_tabs():
    assert "See an example" not in labels(app.build_app(str(CONFIG)))


def test_a_clip_over_the_limit_is_refused_at_upload_before_any_clicking(tmp_path):
    demo = app.build_app(str(CONFIG), limits=Limits(max_frames=30))
    [on_upload] = [f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "on_upload"]
    frame, _, _, status, *_ = on_upload(str(make_video(tmp_path / "long.mp4", n_frames=40)))
    assert frame is None and "Trim" in status
    frame, _, _, status, *_ = on_upload(str(make_video(tmp_path / "ok.mp4", n_frames=20)))
    assert frame is not None and "corners" in status


def test_badly_placed_corners_are_refused_before_any_gpu_time(tmp_path):
    def detect(*args):
        raise AssertionError("the models were used")

    out = analyze(str(make_video(tmp_path / "v.mp4")), [(10, 10)] * 4, str(CONFIG), tmp_path, detect)
    assert out[:3] == (None, None, None) and "corners" in out[3]


def dependencies(demo):
    """The app's events by what they call, as the browser gets them."""
    names = {i: getattr(f.fn, "__name__", "") for i, f in demo.fns.items()}
    return names, demo.config["dependencies"]


def test_a_new_upload_stops_the_analysis_of_the_last_clip():
    # Otherwise the last clip's results appear under the new one when they are ready.
    names, deps = dependencies(app.build_app(str(CONFIG)))
    [upload] = [d for d in deps if names[d["id"]] == "on_upload"]
    [run] = [d for d in deps if names[d["id"]] == "run"]
    assert any(run["id"] in d["cancels"] and d["targets"] == upload["targets"] for d in deps)


def test_a_corner_clicked_before_the_last_one_shows_still_counts():
    # Gradio's default drops a click made while the last one is being answered, about a second on the public page.
    names, deps = dependencies(app.build_app(str(CONFIG)))
    [click] = [d for d in deps if names[d["id"]] == "on_click"]
    assert click["trigger_mode"] == "multiple"
    assert click["show_progress"] == "hidden"  # the loading layer covers the picture and takes the clicks


def test_a_corner_clicked_while_the_picture_reloads_is_held_until_it_is_there():
    # Each corner sends a new picture. Gradio drops clicks until it has loaded, so the page's script holds them.
    demo = app.build_app(str(CONFIG))
    [picture] = [c for c in demo.config["components"] if c["props"].get("label") == "Click the 4 outer court corners"]
    scripts = [d["js"] for d in demo.config["dependencies"] if any(event == "load" for _, event in d["targets"])]
    assert picture["props"]["elem_id"] and any(f"#{picture['props']['elem_id']}" in str(js) for js in scripts)


def test_the_length_limit_is_given_in_the_clips_own_seconds(tmp_path):
    video = make_video(tmp_path / "phone.mp4", n_frames=130, fps=60)
    assert "2 seconds at this clip's 60 frames a second" in check_clip(str(video), Limits(max_frames=120))


def test_without_limits_a_long_clip_is_not_read_to_its_end_on_upload(tmp_path, monkeypatch):
    read_up_to = []
    real = app.count_frames
    monkeypatch.setattr(app, "count_frames", lambda path, stop_at: read_up_to.append(stop_at) or real(path, stop_at))
    assert check_clip(str(make_video(tmp_path / "match.mp4", n_frames=40)), None) is None
    assert read_up_to == [1]


def test_the_frame_slider_reaches_the_end_when_the_container_does_not_state_its_length(tmp_path, monkeypatch):
    real = app.read_video_meta
    monkeypatch.setattr(app, "read_video_meta", lambda p: replace(real(p), n_frames=0))
    demo = app.build_app(str(CONFIG))
    [on_upload] = [f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "on_upload"]
    assert on_upload(str(make_video(tmp_path / "v.webm.mp4", n_frames=40)))[4].maximum == 39


def test_uploads_that_never_finished_are_cleared_and_nothing_else(tmp_path):
    # Gradio writes an upload to a loose tmp* file and moves it into a folder once it is complete.
    for name in ("tmpold", "tmpnew", "other.txt"):
        (tmp_path / name).write_text("x")
    (tmp_path / "tmpfolder").mkdir()
    long_ago = time.time() - 7200
    for name in ("tmpold", "other.txt", "tmpfolder"):
        os.utime(tmp_path / name, (long_ago, long_ago))
    app.clear_partial_uploads(tmp_path, 3600)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other.txt", "tmpfolder", "tmpnew"]
    app.clear_partial_uploads(tmp_path / "missing", 3600)


def test_cleaning_goes_on_after_a_file_error(tmp_path, monkeypatch):
    calls = []

    def clear(folder, max_age_s):
        calls.append(folder)
        if len(calls) == 1:
            raise PermissionError("in use")

    monkeypatch.setattr(app, "clear_old", clear)
    clean_regularly(tmp_path, max_age_s=3600, every_s=0.02, uploads=tmp_path)
    deadline = time.time() + 5
    while len(calls) < 2 and time.time() < deadline:
        time.sleep(0.02)
    assert len(calls) >= 2


def test_the_uploaded_frame_is_forgotten_with_the_upload():
    demo = app.build_app(str(CONFIG), keep_s=3600)
    assert 3600 in [b.time_to_live for b in demo.blocks.values() if isinstance(b, gr.State)]
