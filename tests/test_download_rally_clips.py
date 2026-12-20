import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

from tests.helpers import make_video

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("download_rally_clips", ROOT / "scripts" / "download_rally_clips.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_good_clips_are_kept_and_skipped(tmp_path):
    clip = make_video(tmp_path / "00010.000.mp4", n_frames=50, fps=25.0)
    assert not script.needs_download(clip, expected_s=2.0) and clip.exists()


def test_missing_clips_are_fetched(tmp_path):
    assert script.needs_download(tmp_path / "00010.000.mp4", expected_s=2.0)


def test_broken_clips_are_deleted_and_fetched_again(tmp_path):
    stub = tmp_path / "00916.120.mp4"
    stub.write_bytes(b"\x00" * 261)  # what an interrupted ffmpeg cut left behind
    short = make_video(tmp_path / "00020.000.mp4", n_frames=10, fps=25.0)  # 0.4 s of an expected 2 s
    assert script.needs_download(stub, expected_s=2.0) and not stub.exists()
    assert script.needs_download(short, expected_s=2.0) and not short.exists()


def _rally(start_s):
    return SimpleNamespace(start_s=start_s, end_s=start_s + 2.0)


def _fake_yt_dlp(results, calls, folder):
    """Stands in for subprocess.run: each call takes the next (returncode, stderr, clips it writes)."""
    def run(cmd, **kwargs):
        code, stderr, writes = results[len(calls)]
        calls.append(cmd)
        for start_s in writes:
            make_video(folder / script.clip_name(start_s), n_frames=50, fps=25.0)
        return subprocess.CompletedProcess(cmd, code, stdout="", stderr=stderr)
    return run


def test_a_refused_direct_stream_is_retried_over_hls_for_the_clips_still_missing(tmp_path, monkeypatch):
    calls = []
    forbidden = "ERROR: ffmpeg exited with code 3436169992"  # ffmpeg's HTTP 403
    monkeypatch.setattr(script.subprocess, "run", _fake_yt_dlp([(1, forbidden, [10.0]), (0, "", [20.0])], calls, tmp_path))
    blocked = script.download_match("https://youtu.be/x", tmp_path, [_rally(10.0), _rally(20.0)], section_sleep_s=0)
    assert not blocked and len(calls) == 2
    assert calls[0][calls[0].index("-f") + 1] == script.FORMAT
    assert calls[1][calls[1].index("-f") + 1] == script.HLS_FORMAT
    assert [a for a in calls[1] if a.startswith("*")] == [script.section_arg(20.0, 22.0)]


def test_a_bot_check_stops_without_retrying(tmp_path, monkeypatch):
    calls = []
    bot = "ERROR: [youtube] x: Sign in to confirm you're not a bot"
    monkeypatch.setattr(script.subprocess, "run", _fake_yt_dlp([(1, bot, [])], calls, tmp_path))
    assert script.download_match("https://youtu.be/x", tmp_path, [_rally(10.0)], section_sleep_s=0)
    assert len(calls) == 1
