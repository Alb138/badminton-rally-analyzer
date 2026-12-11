"""Download only the labelled rallies of the ShuttleSet matches, cut frame-exactly (run on your own Wi-Fi).

Usage (about 2.2 GB in total; safe to stop and rerun, finished clips are skipped):
  uv run python scripts/download_rally_clips.py --annotations data/raw/shuttleset/set --out data/rally_clips

Writes <out>/<match>/<start>.mp4 per rally and <out>/rally_manifest.csv (clip start, frame rate, status),
which is what maps ShuttleSet's frame numbers into each clip.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from badminton_analyzer.data.shuttleset import load_shuttleset_strokes
from badminton_analyzer.data.splits import load_splits
from badminton_analyzer.strokes.rallies import clip_name, rally_windows, section_arg
from badminton_analyzer.strokes.videos import FORMAT
from badminton_analyzer.video_io import read_video_meta


def probe(path: Path, expected_s: float) -> tuple[float | None, int | None, str]:
    if not path.exists():
        return None, None, "missing"
    try:
        meta = read_video_meta(path)
    except (FileNotFoundError, ValueError) as exc:
        return None, None, f"unreadable: {exc}"
    ok = meta.fps > 0 and meta.n_frames >= 0.9 * expected_s * meta.fps
    return round(meta.fps, 3), meta.n_frames, "ok" if ok else "too short"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", type=Path, default=Path("data/raw/shuttleset/set"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits/shuttleset.json"))
    parser.add_argument("--out", type=Path, default=Path("data/rally_clips"))
    parser.add_argument("--margin-s", type=float, default=1.0)
    parser.add_argument("--matches", nargs="*", help="only these matches")
    parser.add_argument("--limit-rallies", type=int, default=None, help="only the first N rallies per match (tests)")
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

    rows = []
    for i, (match, w) in enumerate(windows.groupby("match_id", sort=True), start=1):
        folder = args.out / match
        todo = [r for r in w.itertuples() if not (folder / clip_name(r.start_s)).exists()]
        if todo:
            cmd = [sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f", FORMAT, "--force-keyframes-at-cuts",
                   "-o", str(folder / "%(section_start)09.3f.%(ext)s")]
            for r in todo:
                cmd += ["--download-sections", section_arg(r.start_s, r.end_s)]
            result = subprocess.run([*cmd, urls[match]], capture_output=True, text=True)
            if result.returncode != 0:
                print(f"  yt-dlp: {(result.stderr or result.stdout).strip().splitlines()[-1:]}", flush=True)
        for r in w.itertuples():
            fps, frames, status = probe(folder / clip_name(r.start_s), r.end_s - r.start_s)
            rows.append({"match_id": match, "set_id": r.set_id, "rally": r.rally, "start_s": round(r.start_s, 3),
                         "end_s": round(r.end_s, 3), "ann_fps": r.ann_fps, "file": f"{match}/{clip_name(r.start_s)}",
                         "clip_fps": fps, "clip_frames": frames, "status": status})
        done = sum(1 for row in rows if row["match_id"] == match and row["status"] == "ok")
        print(f"{i}/{windows['match_id'].nunique()} {match}: {done}/{len(w)} rallies ok", flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(manifest_path, index=False)  # saved as it goes
    m = pd.DataFrame(rows)
    print(f"rallies ok: {(m['status'] == 'ok').sum()}/{len(m)}; manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
