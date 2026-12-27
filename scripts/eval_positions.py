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

from badminton_analyzer.position_eval import by_depth, evaluate_positions, movement, score_positions
from badminton_analyzer.tracking.report import END, START, write_results

RUN_CSV = Path("docs/results/positions_run/positions_eval.csv.gz")
TEMPLATE = f"# Player Position Results\n\n{START}\n{END}\n\n## Notes\n"


def run(args) -> int:
    from badminton_analyzer.data.shuttleset import load_shuttleset_strokes
    from badminton_analyzer.data.splits import load_splits
    from badminton_analyzer.pipeline import load_pipeline_config
    from badminton_analyzer.pose import YoloPoseEstimator

    # Read before the run: a commit made while it runs isn't the code that ran.
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    cfg = load_pipeline_config(args.config)
    wanted = set(load_splits(args.splits)[args.split])
    manifest = pd.read_csv(args.clips_manifest)
    manifest = manifest[manifest["match_id"].isin(wanted)]
    if args.limit_rallies:
        manifest = manifest.groupby("match_id").head(args.limit_rallies)
    strokes = load_shuttleset_strokes(args.annotations)
    homography = pd.read_csv(args.annotations / "homography.csv").set_index("video")
    pose = YoloPoseEstimator.from_config(cfg.pose)
    rows, info = evaluate_positions(manifest, args.clips_manifest.parent, strokes[strokes["match_id"].isin(wanted)],
                                    homography, pose, cfg, progress=lambda s: print(s, flush=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.round(3).to_csv(args.out, index=False)
    args.out.with_name("positions_run.json").write_text(json.dumps({
        "split": args.split, "rallies": len(manifest), **info, "date": date.today().isoformat(),
        "commit": commit, "pose_weights": Path(cfg.pose["weights"]).name, "conf": cfg.pose["conf"],
        "imgsz": cfg.pose.get("imgsz", 640),
        "side_margin_m": cfg.pose["side_margin_m"], "end_margin_m": cfg.pose["end_margin_m"]}, indent=2) + "\n",
        encoding="utf-8")
    print(f"{len(rows)} positions from {len(manifest)} rallies, {len(info['failed_clips'])} clips failed -> {args.out}")
    return 0


def cell(value: float, spec: str, unit: str = "") -> str:
    return "–" if value != value else f"{value:{spec}}{unit}"


def fmt_row(label: str, s: dict) -> str:
    return (f"| {label} | {s['n']:,} | {cell(s['seen'], '.1%')} | {cell(s['median_m'], '.2f', ' m')} "
            f"| {cell(s['p90_m'], '.2f', ' m')} | {cell(s['within_1m'], '.1%')} | {cell(s['found_within_1m'], '.1%')} |")


def coverage(rows: pd.DataFrame, info: dict) -> str:
    out = info["left_out"]
    why = [(out["no_position"], "no labelled position"),
           (out["same_side"], "both players labelled on the same side of the net"),
           (out["past_end"], "a frame past the end of its clip")]
    reasons = "; ".join(f"{n} {'has' if n == 1 else 'have'} {what}" for n, what in why if n)
    rallies = rows.groupby(["match_id", "set_id", "rally"]).ngroups
    return (f"{len(rows) // 2:,} of the {info['hits']:,} labelled hits are compared, from {rallies} of the "
            f"{info['rallies']} rallies." + (f" Left out: {reasons}." if reasons else ""))


def score(args) -> int:
    rows = pd.read_csv(args.input)
    info = json.loads(args.input.with_name("positions_run.json").read_text(encoding="utf-8"))
    sides = {side: rows[rows["side"] == side] for side in ("near", "far")}
    lines = ["Both players' positions at the labelled hits in the held-out test matches' rally clips. Errors are "
             "distances on the court between the found and the labelled position.", "", coverage(rows, info), "",
             "| Player | Labelled positions | Found | Median error | 90% are within | Within 1 m, when found "
             "| Found and within 1 m |", "| --- | --- | --- | --- | --- | --- | --- |",
             *(fmt_row(f"{side} player", score_positions(g)) for side, g in sides.items()),
             "", "Typical offset away from the camera (positive: found further from it than the label):", "",
             "| Player | Median offset |", "| --- | --- |",
             *(f"| {side} player | {score_positions(g)['away_m']:+.2f} m |" for side, g in sides.items()),
             "", "### Per match", "",
             "| Match | Near player found | Near median error | Far player found | Far median error |",
             "| --- | --- | --- | --- | --- |"]
    for match, g in rows.groupby("match_id"):
        near, far = (score_positions(g[g["side"] == side]) for side in ("near", "far"))
        lines.append(f"| {match} | {cell(near['seen'], '.1%')} | {cell(near['median_m'], '.2f', ' m')} "
                     f"| {cell(far['seen'], '.1%')} | {cell(far['median_m'], '.2f', ' m')} |")
    lines += ["", "### By place on the court", "", "Metres from the player's own back line, by the label (the net is at "
              "6.7 m):", "", "| Metres | Near player found | Near offset | Far player found | Far offset |",
              "| --- | --- | --- | --- | --- |"]
    lines += [f"| {d.metres} | {cell(d.near_found, '.1%')} | {cell(d.near_away_m, '+.2f', ' m')} "
              f"| {cell(d.far_found, '.1%')} | {cell(d.far_away_m, '+.2f', ' m')} |" for d in by_depth(rows).itertuples()]
    lines += ["", "### Movement between hits", "", "Straight-line movement from one labelled hit to the next, added up "
              "where the player was found at both:", "",
              "| Player | Pairs of hits | Labelled | Found | Found against labelled |", "| --- | --- | --- | --- | --- |"]
    for side, g in sides.items():
        m = movement(g)
        change = m["found_m"] / m["label_m"] - 1 if m["label_m"] else float("nan")
        lines.append(f"| {side} player | {m['pairs']:,} | {m['label_m']:,.0f} m | {m['found_m']:,.0f} m "
                     f"| {cell(change, '+.1%')} |")
    lines += ["", f"_{len(info['failed_clips'])} clips failed; pose model {info['pose_weights']} at {info.get('imgsz', 640)} px, run {info['date']} at "
                  f"commit `{info['commit']}`._"]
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
