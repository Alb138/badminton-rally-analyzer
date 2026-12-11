"""Extract hitter pose sequences and hitter clips for every labelled stroke of every usable match.

Meant to run on Kaggle (see kaggle/strokes/). Usage:
  python scripts/extract_strokes.py --videos DIR --report videos_report.csv --annotations data/raw/shuttleset/set \
      --out /kaggle/working/strokes [--matches M1 M2 ...]
Writes <out>/<match>.npz + .csv per match and <out>/extract_report.csv.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from badminton_analyzer.data.shuttleset import load_shot_class_map, load_shuttleset_strokes
from badminton_analyzer.data.splits import load_splits
from badminton_analyzer.pose import YoloPoseEstimator
from badminton_analyzer.strokes.extract import extract_match
from badminton_analyzer.strokes.table import build_stroke_table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True, help="videos_report.csv from the download step")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--class-map", type=Path, default=Path("configs/shot_classes.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits/shuttleset.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", default="yolov8m-pose.pt")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--matches", nargs="*", help="only these matches (default: every usable one)")
    args = parser.parse_args()

    report = pd.read_csv(args.report, keep_default_na=False)
    usable = set(report[(report["status"] == "ok") & (report["issues"] == "")]["match_id"])
    splits = load_splits(args.splits)
    wanted = sorted((set(splits["train"]) | set(splits["val"]) | set(splits["test"])) & usable)
    if args.matches:
        wanted = [m for m in wanted if m in set(args.matches)]
    strokes = load_shuttleset_strokes(args.annotations)
    table = build_stroke_table(strokes[strokes["match_id"].isin(wanted)], load_shot_class_map(args.class_map))
    estimator = YoloPoseEstimator(args.weights)

    rows = []
    for i, match in enumerate(wanted, start=1):
        start = time.time()
        counts = extract_match(args.videos / f"{match}.mp4", table[table["match_id"] == match], estimator,
                               args.out / match, batch=args.batch)
        rows.append({"match_id": match, **counts, "seconds": round(time.time() - start, 1)})
        print(f"{i}/{len(wanted)} {match}: {json.dumps(counts)} in {rows[-1]['seconds']}s", flush=True)
        pd.DataFrame(rows).to_csv(args.out / "extract_report.csv", index=False)  # saved as it goes
    total = pd.DataFrame(rows)[["kept", "no_location", "no_hitter", "short_video"]].sum().to_dict()
    print(f"total: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
