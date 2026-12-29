"""Score the shot classifiers on the held-out test matches and write docs/results/shots.md.

Usage:
  uv run python scripts/eval_shots.py --runs pose=outputs/kaggle/shot_pose/run video=outputs/kaggle/shot_video/run
Each run folder holds predictions_test.csv, metrics.csv, config.json and best.pt (from train_shots.py);
source_commit.txt is looked for in the run folder and its parent.
"""
import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from badminton_analyzer.data.shuttleset import MERGED_CLASSES
from badminton_analyzer.shotmodels.metrics import confusion, macro_f1, per_class_f1
from badminton_analyzer.tracking.report import END, START, write_results

N = len(MERGED_CLASSES)
TEMPLATE = f"""# Shot Recognition Results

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


def commit_of(run: Path) -> str:
    for folder in (run, run.parent):
        if (folder / "source_commit.txt").exists():
            return (folder / "source_commit.txt").read_text(encoding="utf-8").strip()[:7]
    return "?"


def fmt(x: float) -> str:
    return "–" if x != x else f"{x:.3f}"  # NaN -> dash


def render(runs: dict[str, Path]) -> str:
    preds = {name: pd.read_csv(run / "predictions_test.csv") for name, run in runs.items()}
    shared = set.intersection(*(set(p["stroke_id"]) for p in preds.values()))
    left_out = len(set.union(*(set(p["stroke_id"]) for p in preds.values()))) - len(shared)
    preds = {name: p[p["stroke_id"].isin(shared)].sort_values("stroke_id").reset_index(drop=True) for name, p in preds.items()}
    first = next(iter(preds.values()))
    y = first["label"].to_numpy()
    lines = [f"Test split: {len(first)} strokes from {first['match_id'].nunique()} held-out match(es). "
             "Macro-F1 weighs all 8 shot types equally.", ""]
    if left_out:
        lines += [f"All models are scored on the same strokes; {left_out} more that not every model could be scored on are left out.", ""]

    lines += ["| Model | Test macro-F1 | Test accuracy | Val macro-F1 (best epoch) | Best epoch | Epochs run |",
              "| --- | --- | --- | --- | --- | --- |"]
    for name, run in runs.items():
        p, m = preds[name], pd.read_csv(run / "metrics.csv")
        best = m.loc[m["val_macro_f1"].idxmax()]
        lines.append(f"| {name} | {fmt(macro_f1(p['label'], p['pred'], N))} | {fmt((p['label'] == p['pred']).mean())} "
                     f"| {fmt(best['val_macro_f1'])} | {int(best['epoch'])} | {len(m)} |")
    majority = int(np.bincount(y, minlength=N).argmax())
    const = np.full_like(y, majority)
    lines.append(f"| majority class ({MERGED_CLASSES[majority]}) | {fmt(macro_f1(y, const, N))} "
                 f"| {fmt((y == const).mean())} | – | – | – |")
    lines += ["", "The majority line always predicts the test set's most common shot type, a ceiling for any "
              "constant guess.", "", "### Per-class F1 (test)", "",
              "| Shot type | Test strokes | " + " | ".join(runs) + " |", ("| --- | --- |" + " --- |" * len(runs))]
    f1s = {name: per_class_f1(p["label"], p["pred"], N) for name, p in preds.items()}
    counts = np.bincount(y, minlength=N)
    for k, cls in enumerate(MERGED_CLASSES):
        lines.append(f"| {cls} | {counts[k]} | " + " | ".join(fmt(f1s[name][k]) for name in runs) + " |")
    for name, p in preds.items():
        cm = confusion(p["label"], p["pred"], N)
        lines += ["", f"### Confusion matrix: {name} (rows true, columns predicted)", "",
                  "| true \\ predicted | " + " | ".join(MERGED_CLASSES) + " |", "| --- " * (N + 1) + "|"]
        lines += [f"| {cls} | " + " | ".join(str(v) for v in cm[k]) + " |" for k, cls in enumerate(MERGED_CLASSES)]
    lines += ["", "### Where these scores came from", ""]
    for name, run in runs.items():
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        weights = f"best.pt sha256 {sha256(run / 'best.pt')[:8]}" if (run / "best.pt").exists() else "no best.pt here"
        lines.append(f"- {name}: trained at commit {commit_of(run)}, {cfg.get('epochs', '?')} epochs; {weights}; "
                     f"scored {date.today().isoformat()}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True, help="name=run_folder ...")
    parser.add_argument("--out", type=Path, default=Path("docs/results/shots.md"))
    args = parser.parse_args()
    runs = {}
    for spec in args.runs:
        name, _, folder = spec.partition("=")
        if not folder:
            parser.error(f"--runs takes name=folder, got {spec!r}")
        runs[name] = Path(folder)
    block = render(runs)
    write_results(args.out, block, TEMPLATE)
    print(block)
    return 0


if __name__ == "__main__":
    sys.exit(main())
