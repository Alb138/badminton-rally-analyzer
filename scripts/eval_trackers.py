"""Score shuttle trackers on NYCU splits with the TrackNet protocol and write a results table.

Usage:
  uv run python scripts/eval_trackers.py --trackers tracknetv3 tracknet yolo \
      --splits test amateur_test --out docs/results/tracking.md

Each (tracker, split) summary and each scored rally is cached in outputs/eval/ together with a
fingerprint of the tracker (its config and a SHA-256 of its weights). A cached score is reused only
when the fingerprint still matches, so retrained weights are always rescored; --force rescores
everything. The tables in --out are regenerated between the results markers; anything written
outside them (analysis, notes) is kept.
"""
import argparse
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from badminton_analyzer.data.nycu import index_nycu
from badminton_analyzer.data.splits import load_splits
from badminton_analyzer.tracking.evaluate import evaluate_tracker, summarize, tracker_fingerprint
from badminton_analyzer.tracking.factory import make_tracker
from badminton_analyzer.tracking.report import render, write_results


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trackers", nargs="+", required=True)
    parser.add_argument("--splits", nargs="+", default=["test", "amateur_test"])
    parser.add_argument("--trackers-config", type=Path, default=Path("configs/trackers.yaml"))
    parser.add_argument("--nycu-root", type=Path, default=Path("data/raw/nycu"))
    parser.add_argument("--splits-file", type=Path, default=Path("configs/splits/nycu.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--out", type=Path, default=Path("docs/results/tracking.md"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    tracker_cfgs = yaml.safe_load(args.trackers_config.read_text(encoding="utf-8"))
    splits = load_splits(args.splits_file)
    rallies = index_nycu(args.nycu_root)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    for name in args.trackers:
        if name not in tracker_cfgs:
            parser.error(f"unknown tracker {name!r}; known: {', '.join(sorted(tracker_cfgs))}")
        fingerprint = tracker_fingerprint(tracker_cfgs[name])
        tracker = None
        for split in args.splits:
            cache = args.cache_dir / f"{name}__{split}.json"
            if cache.exists() and not args.force:
                if json.loads(cache.read_text(encoding="utf-8")).get("fingerprint") == fingerprint:
                    print(f"[{name}/{split}] cached", file=sys.stderr)
                    continue
                print(f"[{name}/{split}] tracker or weights changed since the cached score; rescoring", file=sys.stderr)
            tracker = tracker or make_tracker(tracker_cfgs[name])
            subset = [r for r in rallies if r.match_id in set(splits[split])]

            def progress(i, n, rally, name=name, split=split):
                print(f"[{name}/{split}] {i + 1}/{n} {rally.match_id}/{rally.rally_id}", file=sys.stderr, flush=True)

            rally_cache = args.cache_dir / "rallies" / f"{name}__{split}"
            if args.force:
                shutil.rmtree(rally_cache, ignore_errors=True)
            results = evaluate_tracker(tracker, subset, progress=progress, cache_dir=rally_cache,
                                       fingerprint=fingerprint)
            summary = {
                "tracker": name, "split": split, **summarize(results), "fingerprint": fingerprint,
                "provenance": {"scored": datetime.date.today().isoformat(), "git_sha": git_sha(),
                               "weights_sha256": fingerprint["weights_sha256"]},
                "per_rally": [{"match": r.match_id, "rally": r.rally_id, "counts": r.counts.__dict__,
                               "frames": r.n_frames, "seconds": r.seconds} for r in results],
            }
            cache.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[{name}/{split}] F1 {summary['f1']:.3f} at {summary['fps']:.1f} fps", file=sys.stderr)

    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.cache_dir.glob("*__*.json"))]
    write_results(args.out, render(summaries, args.splits))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
