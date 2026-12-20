"""Download only the labelled rallies of the ShuttleSet matches, cut frame-exactly (run on your own Wi-Fi).

Usage (about 3 GB in total; safe to stop and rerun, finished clips are skipped):
  uv run python scripts/download_rally_clips.py --annotations data/raw/shuttleset/set --out data/rally_clips

Writes <out>/<match>/<start>.mp4 per rally and <out>/rally_manifest.csv (clip start, frame rate, status),
which is what maps ShuttleSet's frame numbers into each clip.

Test matches come first, then val, then train, and the downloads are paced. If YouTube answers "Sign in
to confirm you're not a bot" (it flags an IP address after many downloads), the script stops at once
(exit code 2); wait a few hours and rerun.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from badminton_analyzer.data.shuttleset import load_shuttleset_strokes
from badminton_analyzer.data.splits import load_splits
from badminton_analyzer.strokes.rallies import clip_name, download_order, is_bot_block, rally_windows, section_arg
from badminton_analyzer.strokes.videos import FORMAT
from badminton_analyzer.video_io import read_video_meta

HLS_FORMAT = FORMAT + "[protocol^=m3u8]"


def probe(path: Path, expected_s: float) -> tuple[float | None, int | None, str]:
    if not path.exists():
        return None, None, "missing"
    try:
        meta = read_video_meta(path)
    except (FileNotFoundError, ValueError) as exc:
        return None, None, f"unreadable: {exc}"
    ok = meta.fps > 0 and meta.n_frames >= 0.9 * expected_s * meta.fps
    return round(meta.fps, 3), meta.n_frames, "ok" if ok else "too short"


def needs_download(path: Path, expected_s: float) -> bool:
    """True if the clip is missing or broken; a broken one (e.g. left by an interrupted cut) is deleted."""
    if not path.exists():
        return True
    if probe(path, expected_s)[2] == "ok":
        return False
    path.unlink()
    return True


def download_match(url: str, folder: Path, todo: list, section_sleep_s: float,
                   cookies_from_browser: str | None = None) -> bool:
    """Fetch the given rallies (objects with start_s/end_s); True if YouTube's bot check stopped it.

    YouTube sometimes refuses one video's direct stream (ffmpeg reports HTTP 403 on every cut) while its HLS
    stream of the same 720p video works, so after any other failure the clips still missing are fetched over HLS.
    """
    for fmt in (FORMAT, HLS_FORMAT):
        if fmt == HLS_FORMAT:
            todo = [r for r in todo if needs_download(folder / clip_name(r.start_s), r.end_s - r.start_s)]
            if not todo:
                return False
        cmd = [sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f", fmt, "--force-keyframes-at-cuts",
               "--sleep-requests", "1.5", "--sleep-interval", str(section_sleep_s),
               "--max-sleep-interval", str(3 * section_sleep_s), "-o", str(folder / "%(section_start)09.3f.%(ext)s")]
        if cookies_from_browser:
            cmd += ["--cookies-from-browser", cookies_from_browser]
        for r in todo:
            cmd += ["--download-sections", section_arg(r.start_s, r.end_s)]
        result = subprocess.run([*cmd, url], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode == 0:
            return False
        message = (result.stderr or result.stdout).strip()
        print(f"  yt-dlp ({'HLS' if fmt == HLS_FORMAT else 'direct'}): {message.splitlines()[-1:]}", flush=True)
        if is_bot_block(message):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", type=Path, default=Path("data/raw/shuttleset/set"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits/shuttleset.json"))
    parser.add_argument("--out", type=Path, default=Path("data/rally_clips"))
    parser.add_argument("--margin-s", type=float, default=1.0)
    parser.add_argument("--matches", nargs="*", help="only these matches")
    parser.add_argument("--limit-rallies", type=int, default=None, help="only the first N rallies per match (tests)")
    parser.add_argument("--pause-s", type=float, default=90.0, help="wait between matches that downloaded something")
    parser.add_argument("--section-sleep-s", type=float, default=2.0,
                        help="yt-dlp waits this long (up to 3x, random) before each rally clip")
    parser.add_argument("--cookies-from-browser", default=None,
                        help="passed to yt-dlp (e.g. firefox); uses that browser's YouTube login")
    args = parser.parse_args()

    splits = load_splits(args.splits)
    wanted = sorted(set(splits["train"]) | set(splits["val"]) | set(splits["test"]))
    if args.matches:
        wanted = [m for m in wanted if m in set(args.matches)]
    strokes = load_shuttleset_strokes(args.annotations)
    windows = rally_windows(strokes[strokes["match_id"].isin(wanted)], args.margin_s)
    if args.limit_rallies:
        windows = windows.groupby("match_id").head(args.limit_rallies).reset_index(drop=True)
    urls = pd.read_csv(args.annotations / "match.csv").set_index("video")["url"]
    manifest_path = args.out / "rally_manifest.csv"

    order = [m for m in download_order(splits) if m in set(windows["match_id"])]
    by_match = dict(tuple(windows.groupby("match_id")))
    rows, blocked = [], None
    for i, match in enumerate(order, start=1):
        w, folder = by_match[match], args.out / match
        todo = [r for r in w.itertuples() if needs_download(folder / clip_name(r.start_s), r.end_s - r.start_s)]
        if todo and not blocked:
            if download_match(urls[match], folder, todo, args.section_sleep_s, args.cookies_from_browser):
                blocked = match
        for r in w.itertuples():  # every match is listed, so clips from earlier runs are always in the manifest
            fps, frames, status = probe(folder / clip_name(r.start_s), r.end_s - r.start_s)
            rows.append({"match_id": match, "set_id": r.set_id, "rally": r.rally, "start_s": round(r.start_s, 3),
                         "end_s": round(r.end_s, 3), "ann_fps": r.ann_fps, "file": f"{match}/{clip_name(r.start_s)}",
                         "clip_fps": fps, "clip_frames": frames, "status": status})
        done = sum(1 for row in rows if row["match_id"] == match and row["status"] == "ok")
        if not blocked or done:
            print(f"{i}/{len(order)} {match}: {done}/{len(w)} rallies ok", flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).sort_values(["match_id", "start_s"]).to_csv(manifest_path, index=False)  # as it goes
        if todo and not blocked and i < len(order):
            time.sleep(args.pause_s)
    m = pd.DataFrame(rows)
    print(f"rallies ok: {(m['status'] == 'ok').sum()}/{len(m)}; manifest: {manifest_path}")
    if blocked:
        print(f"STOPPED at {blocked}: YouTube is asking this connection to prove it isn't a bot. Wait a few "
              "hours (often until tomorrow), then rerun the same command; finished clips are kept.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
