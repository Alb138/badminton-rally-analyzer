"""Download the ShuttleSet match videos (720p, video only) and check each against its annotations.

Legacy: YouTube now blocks Kaggle's addresses, so Phase 3 downloads only the labelled rallies on your own
connection instead (scripts/download_rally_clips.py, docs/training.md). Kept for full-video checks. Usage:
  python scripts/download_shuttleset_videos.py --annotations data/raw/shuttleset/set \
      --splits configs/splits/shuttleset.json --out /kaggle/working/videos --report /kaggle/working/videos_report.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from badminton_analyzer.data.shuttleset import load_shuttleset_strokes
from badminton_analyzer.data.splits import load_splits
from badminton_analyzer.strokes.table import annotation_fps
from badminton_analyzer.strokes.videos import check_video, download_matches, yt_dlp_download
from badminton_analyzer.video_io import read_video_meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", type=Path, required=True, help="ShuttleSet set/ folder (with match.csv)")
    parser.add_argument("--splits", type=Path, default=Path("configs/splits/shuttleset.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--pause-s", type=float, default=20.0)
    parser.add_argument("--limit", type=int, default=None, help="only the first N matches (smoke runs)")
    args = parser.parse_args()

    splits = load_splits(args.splits)
    wanted = sorted(set(splits["train"]) | set(splits["val"]) | set(splits["test"]))[: args.limit]
    matches = pd.read_csv(args.annotations / "match.csv").set_index("video")
    strokes = load_shuttleset_strokes(args.annotations)
    ann_fps = {m: annotation_fps(g) for m, g in strokes[strokes["match_id"].isin(wanted)].groupby("match_id")}

    items = [(m, matches.at[m, "url"]) for m in wanted]
    status = {}
    for i, item in enumerate(items, start=1):  # one at a time, so progress shows in the Kaggle log
        status.update(download_matches([item], args.out, yt_dlp_download, pause_s=args.pause_s))
        print(f"{i}/{len(items)} {item[0]}: {status[item[0]]}", flush=True)

    rows = []
    for m in wanted:
        row = {"match_id": m, "status": status[m], "video_fps": None, "video_minutes": None,
               "ann_fps": ann_fps.get(m), "issues": ""}
        if status[m] == "ok":
            meta = read_video_meta(args.out / f"{m}.mp4")
            row["video_fps"] = round(meta.fps, 3)
            row["video_minutes"] = round(meta.n_frames / meta.fps / 60, 2) if meta.fps else 0.0
            row["issues"] = "; ".join(check_video(meta.fps, row["video_minutes"], ann_fps[m],
                                                  float(matches.at[m, "duration"])))
        rows.append(row)
    report = pd.DataFrame(rows)
    report.to_csv(args.report, index=False)
    usable = report[(report["status"] == "ok") & (report["issues"] == "")]
    print(f"usable videos: {len(usable)}/{len(report)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
