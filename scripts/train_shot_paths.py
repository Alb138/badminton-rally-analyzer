"""The shot namer that reads the tracked paths: train it, and score it on matches it has not seen.

  train   on the training matches' saved tables; the epoch that does best on the validation matches is kept
          uv run python scripts/train_shot_paths.py train --train RUN/train_1 RUN/train_2 --val RUN2/val
  score   on another split: at the labelled hits (predictions_test.csv, for eval_shots.py), and at the hits the
          pipeline finds by itself (whole_chain.json)
          uv run python scripts/train_shot_paths.py score --input RUN2/test --found HITS/test/hits_eval.csv

Each folder is the output of `eval_hits.py run --tables`: hits_eval.csv and tables/.
"""
import argparse
import copy
import json
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from badminton_analyzer.data.shuttleset import MERGED_CLASSES, load_shot_class_map, load_shuttleset_strokes
from badminton_analyzer.hit_eval import match_hits
from badminton_analyzer.shotmodels.metrics import macro_f1
from badminton_analyzer.shotmodels.path_model import WEIGHTS, load_model, name_shots, probabilities, save_model
from badminton_analyzer.shotmodels.path_train import all_examples, fit, load_named_rallies, stroke_table

N = len(MERGED_CLASSES)
RUN = Path("outputs/shot_paths")


def labels(args) -> dict:
    return stroke_table(load_shuttleset_strokes(args.annotations), load_shot_class_map(args.class_map))


def predictions(ids: list[str], y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"stroke_id": ids, "match_id": [i.split("|")[0] for i in ids], "label": y, "pred": p.argmax(axis=1),
                         **{f"p_{k}": p[:, k].round(5) for k in range(N)}})


def train(args) -> int:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.time()
    table = labels(args)
    rallies = [r for folder in args.train for r in load_named_rallies(folder, table)]
    val = load_named_rallies(args.val, table)
    if {r.match_id for r in rallies} & {r.match_id for r in val}:
        raise SystemExit("a match is in both the training and the validation folder")
    windows, y, ids = all_examples(val)
    print(f"{len(rallies)} training rallies, {len(y)} validation strokes ({time.time() - start:.0f} s, {device})", flush=True)
    rows, best = [], {}

    def after_epoch(epoch: int, loss: float, net) -> None:
        p = probabilities(net, windows, device)
        rows.append({"epoch": epoch, "train_loss": round(loss, 5), "val_macro_f1": round(macro_f1(y, p.argmax(1), N), 5),
                     "val_accuracy": round(float((p.argmax(1) == y).mean()), 5), "seconds": round(time.time() - start, 1)})
        print(rows[-1], flush=True)
        if rows[-1]["val_macro_f1"] >= max(r["val_macro_f1"] for r in rows):
            best.update(net=copy.deepcopy(net), p=p, epoch=epoch)

    fit(rallies, epochs=args.epochs, seed=args.seed, device=device, progress=after_epoch)
    args.run.mkdir(parents=True, exist_ok=True)
    save_model(best["net"], args.run / "best.pt", commit=commit, seed=args.seed, epoch=best["epoch"])
    if args.out:
        save_model(best["net"], args.out, commit=commit, seed=args.seed, epoch=best["epoch"])
    pd.DataFrame(rows).to_csv(args.run / "metrics.csv", index=False)
    predictions(ids, y, best["p"]).to_csv(args.run / "predictions_val.csv", index=False)
    (args.run / "source_commit.txt").write_text(commit + "\n", encoding="utf-8")
    (args.run / "config.json").write_text(json.dumps({
        "model": "paths", "epochs": args.epochs, "seed": args.seed, "date": date.today().isoformat(),
        "training_matches": sorted({r.match_id for r in rallies}), "training_rallies": len(rallies),
        "parameters": sum(p.numel() for p in best["net"].parameters())}, indent=2) + "\n", encoding="utf-8")
    print(f"kept epoch {best['epoch']}; {args.run / 'best.pt'}: {(args.run / 'best.pt').stat().st_size / 1e6:.2f} MB")
    return 0


def whole_chain(rallies: list, found: pd.DataFrame, net, tolerance: int = 5) -> dict:
    """Shots named at the hits the pipeline found, against every labelled stroke with a known type (whoever hit it)."""
    truth, said, strokes = [], [], 0
    for r, f in zip(rallies, found.itertuples()):
        rows = [int(x) // r.track.step for x in f.pred_frames.split()]
        names = dict(zip(rows, name_shots(net, r.track, list(zip(rows, f.pred_hitters.split())))))
        kind = {h: k for h, (_, k) in zip(r.hits, r.strokes)}
        strokes += sum(k in MERGED_CLASSES for _, k in r.strokes)
        for row, h in match_hits(rows, r.hits, tolerance)[3]:
            if kind[h] in MERGED_CLASSES:
                truth.append(MERGED_CLASSES.index(kind[h]))
                said.append(MERGED_CLASSES.index(names[row]) if names[row] in MERGED_CLASSES else -1)
    y, p = np.array(truth), np.array(said)
    return {"labelled_strokes": strokes, "found": len(y), "named_right": int((y == p).sum()),
            "accuracy_of_found": round(float((y == p).mean()), 4), "macro_f1_of_found": round(macro_f1(y[p >= 0], p[p >= 0], N), 4),
            "found_and_named_right": round(float((y == p).sum() / strokes), 4)}


def score(args) -> int:
    net = load_model(str(args.weights))
    rallies = load_named_rallies(args.input, labels(args))
    windows, y, ids = all_examples(rallies)
    out = predictions(ids, y, probabilities(net, windows))
    if args.same_strokes_as:
        wanted = pd.read_csv(args.same_strokes_as)["stroke_id"]
        print(f"{len(out)} strokes, {out['stroke_id'].isin(wanted).sum()} of the {len(wanted)} in {args.same_strokes_as}")
        out = out[out["stroke_id"].isin(wanted)]
    out.to_csv(args.run / f"predictions_{args.split}.csv", index=False)
    rows = pd.read_csv(args.found, dtype=str, keep_default_na=False)
    chain = whole_chain(rallies, rows[rows["error"] == ""], net)
    (args.run / f"whole_chain_{args.split}.json").write_text(json.dumps(chain, indent=2) + "\n", encoding="utf-8")
    print(f"at the labelled hits: {len(out)} strokes, accuracy {(out['label'] == out['pred']).mean():.4f}, "
          f"macro-F1 {macro_f1(out['label'], out['pred'], N):.4f}")
    print("at the hits the pipeline finds:", json.dumps(chain))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--annotations", type=Path, default=Path("data/raw/shuttleset/set"))
    common.add_argument("--class-map", type=Path, default=Path("configs/shot_classes.yaml"))
    common.add_argument("--run", type=Path, default=RUN)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", parents=[common])
    t.add_argument("--train", type=Path, nargs="+", required=True)
    t.add_argument("--val", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=16)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", type=Path, help=f"also save the weights here, e.g. {WEIGHTS.as_posix()}")
    s = sub.add_parser("score", parents=[common])
    s.add_argument("--input", type=Path, required=True)
    s.add_argument("--found", type=Path, required=True, help="hits_eval.csv with the pipeline's hits (eval_hits.py redetect)")
    s.add_argument("--weights", type=Path, default=WEIGHTS)
    s.add_argument("--split", choices=["val", "test"], default="test")
    s.add_argument("--same-strokes-as", type=Path, help="keep only the strokes in this predictions file, to compare models")
    args = parser.parse_args()
    return {"train": train, "score": score}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
