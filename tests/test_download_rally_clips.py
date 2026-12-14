import importlib.util
from pathlib import Path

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
