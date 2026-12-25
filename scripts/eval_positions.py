"""Evaluate the pipeline's player positions against ShuttleSet's labelled positions.

  run    (needs the rally clips; a small GPU is enough):
         uv run python scripts/eval_positions.py run --clips-manifest DIR/rally_manifest.csv
  score  uv run python scripts/eval_positions.py score
"""
import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from badminton_analyzer.position_eval import evaluate_positions, score_positions
from badminton_analyzer.tracking.report import END, START, write_results

RUN_CSV = Path("docs/results/positions_run/positions_eval.csv.gz")
TEMPLATE = f"# Player Position Results\n\n{START}\n{END}\n\n## Notes\n"


def run(args) -> int:
    from badminton_analyzer.data.shuttleset import load_shuttleset_strokes
    from badminton_analyzer.data.splits import load_splits
    from badminton_analyzer.pipeline import load_pipeline_config
    from badminton_analyzer.pose import YoloPoseEstimator

    cfg = load_pipeline_config(args.config)
    wanted = set(load_splits(args.splits)[args.split])
    manifest = pd.read_csv(args.clips_manifest)
    manifest = manifest[manifest["match_id"].isin(wanted)]
    if args.limit_rallies:
        manifest = manifest.groupby("match_id").head(args.limit_rallies)
    strokes = load_shuttleset_strokes(args.annotations)
    homography = pd.read_csv(args.annotations / "homography.csv").set_index("video")
    pose = YoloPoseEstimator(cfg.pose["weights"], conf=float(cfg.pose["conf"]))
    rows, failed = evaluate_positions(manifest, args.clips_manifest.parent, strokes[strokes["match_id"].isin(wanted)],
                                      homography, pose, cfg, progress=lambda s: print(s, flush=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.round(3).to_csv(args.out, index=False)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    args.out.with_name("positions_run.json").write_text(json.dumps({
        "split": args.split, "rallies": len(manifest), "failed_clips": failed, "date": date.today().isoformat(),
        "commit": commit, "pose_weights": Path(cfg.pose["weights"]).name, "conf": cfg.pose["conf"],
        "side_margin_m": cfg.pose["side_margin_m"], "end_margin_m": cfg.pose["end_margin_m"]}, indent=2) + "\n",
        encoding="utf-8")
    print(f"{len(rows)} positions from {len(manifest)} rallies, {len(failed)} clips failed -> {args.out}")
    return 0


def fmt_row(label: str, s: dict) -> str:
    if s["seen"] != s["seen"]:
        return f"| {label} | 0 | – | – | – | – |"
    return (f"| {label} | {s['n']:,} | {s['seen']:.1%} | {s['median_m']:.2f} m | {s['p90_m']:.2f} m "
            f"| {s['within_1m']:.1%} |")


def score(args) -> int:
    rows = pd.read_csv(args.input)
    header = ["| {} | Labelled positions | Player found | Median error | 90% are within | Within 1 m |",
              "| --- | --- | --- | --- | --- | --- |"]
    lines = ["Both players' positions at every labelled hit in the held-out test matches' rally clips. Errors are "
             "distances on the court, over the positions where the player was found.", "",
             header[0].format("Player"), header[1], fmt_row("both", score_positions(rows)),
             *(fmt_row(f"{side} player", score_positions(rows[rows["side"] == side])) for side in ("near", "far")),
             "", "Typical offset away from the camera (positive: placed too far from it):", "",
             "| Player | Median offset |", "| --- | --- |",
             *(f"| {side} player | {score_positions(rows[rows['side'] == side])['away_m']:+.2f} m |"
               for side in ("near", "far")),
             "", "### Per match", "", header[0].format("Match"), header[1],
             *(fmt_row(match, score_positions(g)) for match, g in rows.groupby("match_id"))]
    info_path = args.input.with_name("positions_run.json")
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        lines += ["", f"_{info['rallies']} rallies, {len(info['failed_clips'])} clips failed; pose model "
                      f"{info['pose_weights']}, run {info['date']} at commit `{info['commit']}`._"]
    block = "\n".join(lines)
    write_results(args.out, block, TEMPLATE)
    print(block)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--clips-manifest", type=Path, required=True)
    r.add_argument("--annotations", type=Path, default=Path("data/raw/shuttleset/set"))
    r.add_argument("--splits", type=Path, default=Path("configs/splits/shuttleset.json"))
    r.add_argument("--split", default="test")
    r.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    r.add_argument("--out", type=Path, default=RUN_CSV)
    r.add_argument("--limit-rallies", type=int, default=None, help="first N rallies per match (checks)")
    s = sub.add_parser("score")
    s.add_argument("--input", type=Path, default=RUN_CSV)
    s.add_argument("--out", type=Path, default=Path("docs/results/positions.md"))
    args = parser.parse_args()
    return run(args) if args.command == "run" else score(args)


if __name__ == "__main__":
    sys.exit(main())
