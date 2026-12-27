"""Write the rallies the public page opens on (dashboard/static/rallies): a small clip, its first picture and its analysis.

Usage: uv run python scripts/build_dashboard_rallies.py    # after scripts/make_examples.py
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import pandas as pd
import yaml

from badminton_analyzer.rally_view import view_data
from badminton_analyzer.video_io import read_video_meta

ROOT = Path(__file__).resolve().parents[1]


def ffmpeg(*args) -> None:
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", *map(str, args)], check=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--examples", type=Path, default=ROOT / "configs" / "examples.yaml")
    ap.add_argument("--runs", type=Path, default=ROOT / "outputs" / "space" / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "dashboard" / "static" / "rallies")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    listed = []
    for e in yaml.safe_load(a.examples.read_text(encoding="utf-8"))["examples"]:
        source, run, out = ROOT / e["video"], a.runs / e["id"], a.out / e["id"]
        meta = read_video_meta(source)
        # A key frame every half second, so that jumping to a shot is quick.
        ffmpeg("-i", source, "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "28", "-pix_fmt", "yuv420p", "-g", round(meta.fps / 2),
               "-movflags", "+faststart", out.with_suffix(".mp4"))
        ffmpeg("-i", source, "-frames:v", "1", "-q:v", "4", out.with_suffix(".jpg"))
        data = view_data(pd.read_parquet(run / "frames.parquet"), pd.read_parquet(run / "shots.parquet"), meta.fps, (meta.width, meta.height))
        out.with_suffix(".json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8", newline="\n")
        listed.append({"id": e["id"], "title": e["title"]})
        print(e["id"], *(f"{s} {out.with_suffix(s).stat().st_size / 1e3:.0f} KB" for s in (".mp4", ".jpg", ".json")))
    (a.out / "rallies.json").write_text(json.dumps(listed, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
