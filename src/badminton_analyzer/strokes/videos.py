"""Download ShuttleSet's source videos (meant to run on Kaggle) and check they match the annotations."""
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

FORMAT = "bv*[height<=720][ext=mp4]"  # video only; labels need no audio
MAX_FPS_DIFF = 0.5
MAX_SHORT_MIN = 2.0


def check_video(video_fps: float, video_minutes: float, ann_fps: int, expected_minutes: float) -> list[str]:
    """Problems that would misalign labels with this video; empty when it's usable.

    match.csv's duration counts only play, so a longer video is normal; a much shorter one is not.
    """
    issues = []
    if abs(video_fps - ann_fps) > MAX_FPS_DIFF:
        issues.append(f"fps {video_fps:.2f} differs from annotation fps {ann_fps}")
    if video_minutes < expected_minutes - MAX_SHORT_MIN:
        issues.append(f"video is {video_minutes:.1f} min, shorter than the annotated {expected_minutes:.0f} min")
    return issues


def yt_dlp_download(url: str, out: Path) -> None:
    result = subprocess.run(["yt-dlp", "-q", "--no-warnings", "--no-part", "-f", FORMAT, "-o", str(out), url],
                            capture_output=True, text=True)
    if result.returncode != 0:
        lines = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(lines[-1] if lines else f"yt-dlp exited with {result.returncode}")


def download_matches(items: list[tuple[str, str]], out_dir: Path, downloader: Callable[[str, Path], None],
                     retries: int = 3, pause_s: float = 20) -> dict[str, str]:
    """Download each (match_id, url) to out_dir/<match_id>.mp4; returns 'ok' or the last error per match."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status = {}
    for match_id, url in items:
        out = out_dir / f"{match_id}.mp4"
        if out.exists() and out.stat().st_size > 0:
            status[match_id] = "ok"
            continue
        for attempt in range(1, retries + 1):
            try:
                downloader(url, out)
                status[match_id] = "ok"
                break
            except Exception as exc:  # noqa: BLE001 - any failure is reported per match, the batch continues
                out.unlink(missing_ok=True)
                status[match_id] = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
                if attempt < retries:
                    time.sleep(pause_s * attempt)
    return status
