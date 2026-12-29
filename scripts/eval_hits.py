"""Evaluate hit detection against ShuttleSet's labelled hit frames.

  run    (Kaggle GPU, see kaggle/hits/): tracker + pose + hit detection on every test-match rally clip
         python scripts/eval_hits.py run --clips-manifest DIR/rally_manifest.csv --annotations data/raw/shuttleset/set \
             --tracker-weights models/tracknet_best.pt --out hits_eval.csv
  redetect (locally): try the hit settings in --config on a run's saved tables (run --tables), without videos or a GPU
         python scripts/eval_hits.py redetect --input RUN/hits_eval.csv --tables RUN/tables --out NEW/hits_eval.csv
  score  (locally): python scripts/eval_hits.py score --input hits_eval.csv --out docs/results/hits.md
"""
import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from badminton_analyzer.tracking.report import END, START, write_results

TEMPLATE = f"""# Hit Detection Results

{START}
{END}

## Notes
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def current_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def run(args) -> int:
    from badminton_analyzer.data.shuttleset import load_shuttleset_strokes
    from badminton_analyzer.data.splits import load_excluded, load_splits
    from badminton_analyzer.hit_eval import evaluate_rallies, share_of_matches
    from badminton_analyzer.pipeline import load_pipeline_config
    from badminton_analyzer.pose import YoloPoseEstimator
    from badminton_analyzer.tracking.factory import make_tracker

    # Read before the run: a commit made while it runs isn't the code that ran.
    commit = current_commit()
    cfg = load_pipeline_config(args.config)
    tracker_cfg = dict(cfg.tracker)
    if args.tracker_weights:
        tracker_cfg["weights"] = str(args.tracker_weights)
    pose_weights = args.pose_weights or cfg.pose["weights"]
    cfg = dataclasses.replace(cfg, tracker=tracker_cfg, pose={**cfg.pose, "weights": pose_weights})

    manifest = pd.read_csv(args.clips_manifest)
    wanted = set(load_splits(args.splits)[args.split])
    if args.matches:
        wanted &= set(args.matches)
    if args.exclude:
        wanted -= set(load_excluded(args.exclude))
    manifest = manifest[manifest["match_id"].isin(wanted)]
    if args.share:
        wanted = set(share_of_matches(manifest, *map(int, args.share.split("/"))))
        manifest = manifest[manifest["match_id"].isin(wanted)]
    if args.limit_rallies:
        manifest = manifest.groupby("match_id").head(args.limit_rallies)
    strokes = load_shuttleset_strokes(args.annotations)
    strokes = strokes[strokes["match_id"].isin(wanted)]
    homography = pd.read_csv(args.annotations / "homography.csv").set_index("video")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    weights = Path(tracker_cfg.get("weights", ""))
    args.out.with_name("hits_run.json").write_text(json.dumps({
        "tracker": {k: str(v) for k, v in tracker_cfg.items()},
        "tracker_weights_sha256": sha256(weights) if weights.is_file() else None,
        "pose_weights": str(pose_weights), "pose_imgsz": cfg.pose.get("imgsz", 640), "commit": commit, "hits": dataclasses.asdict(cfg.hits), "split": args.split,
        "matches": sorted(manifest["match_id"].unique()), "date": date.today().isoformat()}, indent=2),
        encoding="utf-8")
    tracker = make_tracker(tracker_cfg)
    pose = YoloPoseEstimator.from_config(cfg.pose)
    rows = evaluate_rallies(manifest, args.clips_manifest.parent, strokes, homography, tracker, pose, cfg, args.out,
                            progress=lambda s: print(s, flush=True), tables=args.tables)
    print(f"rallies: {len(rows)}, with errors: {(rows['error'] != '').sum()}")
    return 0


def redetect(args) -> int:
    from badminton_analyzer.hit_eval import redetect as find_again
    from badminton_analyzer.pipeline import load_pipeline_config

    hits = load_pipeline_config(args.config).hits
    rows = find_again(pd.read_csv(args.input, dtype=str, keep_default_na=False), args.tables, hits)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False)
    info = json.loads(args.input.with_name("hits_run.json").read_text(encoding="utf-8"))
    info.update(hits=dataclasses.asdict(hits), hits_commit=current_commit(), hits_date=date.today().isoformat())
    args.out.with_name("hits_run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{args.out}: {len(rows)} rallies")
    return 0


def fmt_row(label: str, n: int, s: dict) -> str:
    acc = "–" if s["hitter_pairs"] == 0 else f"{s['hitter_accuracy']:.3f} ({s['hitter_pairs']})"
    return (f"| {label} | {n} | {s['tp']} | {s['fp']} | {s['fn']} | {s['precision']:.3f} | {s['recall']:.3f} "
            f"| {s['f1']:.3f} | {acc} |")


def score(args) -> int:
    from badminton_analyzer.hit_eval import score_hits

    rows = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    failed = rows[rows["error"] != ""]
    ok = rows[rows["error"] == ""]
    header = ["| Rallies | n | TP | FP | FN | Precision | Recall | F1 | Hitter side accuracy (pairs) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    lines = [f"Every labelled hit in the rally clips of the held-out test matches; a detection counts if it is within "
             f"±{args.tolerance} frames of a labelled hit (one-to-one). Hitter side accuracy is over matched "
             "pairs whose labelled hitter location is known.", "", *header,
             fmt_row("all rallies", len(ok), score_hits(ok, args.tolerance)), "", "### Per match", "", *header]
    for match, g in ok.groupby("match_id"):
        lines.append(fmt_row(match, len(g), score_hits(g, args.tolerance)))
    if len(failed):
        lines += ["", f"{len(failed)} rallies could not be run and are left out: "
                  + "; ".join(sorted(set(failed["error"].str.split(":").str[0])))]
    run_info = args.input.with_name("hits_run.json")
    if run_info.exists():
        info = json.loads(run_info.read_text(encoding="utf-8"))
        sha = (info.get("tracker_weights_sha256") or "?")[:8]
        commit = args.input.with_name("source_commit.txt")
        at = info.get("commit") or (commit.read_text(encoding="utf-8").strip()[:7] if commit.exists() else "?")
        lines += ["", "### Where these scores came from", "",
                  f"- tracker {info['tracker'].get('kind')} (weights sha256 {sha}), pose {info['pose_weights']} "
                  f"at {info.get('pose_imgsz', 640)} px, "
                  f"run {info['date']} at commit {at}; "
                  + (f"hits found from its saved tables with the {'rule' if 'min_turn_deg' in info['hits'] else 'trained model'} "
                     f"at commit {info['hits_commit']}; "
                     if info.get("hits_commit") else "") + f"scored {date.today().isoformat()}"]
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
    r.add_argument("--tracker-weights", type=Path, help="override the tracker weights in --config")
    r.add_argument("--pose-weights", help="override the pose weights in --config")
    r.add_argument("--out", type=Path, default=Path("outputs/hits/hits_eval.csv"))
    r.add_argument("--tables", type=Path, help="also save each rally's frames table in this folder")
    r.add_argument("--matches", nargs="*")
    r.add_argument("--exclude", type=Path, help="YAML 'match_id: reason' of matches to leave out")
    r.add_argument("--share", help="PART/OF, such as 1/2: only this part of the matches, to split the work over GPUs")
    r.add_argument("--limit-rallies", type=int, default=None, help="first N rallies per match (checks)")
    d = sub.add_parser("redetect")
    d.add_argument("--input", type=Path, required=True)
    d.add_argument("--tables", type=Path, required=True)
    d.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    d.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--input", type=Path, required=True)
    s.add_argument("--out", type=Path, default=Path("docs/results/hits.md"))
    s.add_argument("--tolerance", type=int, default=5, help="frames")
    args = parser.parse_args()
    return {"run": run, "redetect": redetect, "score": score}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
