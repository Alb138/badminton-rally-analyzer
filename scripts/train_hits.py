"""Train the hit model on the training matches' saved tables, and choose its settings on the validation matches.

  uv run python scripts/train_hits.py --train RUN/train_1 RUN/train_2 --val RUN2/val

Each folder is the output of `eval_hits.py run --tables` (kaggle/hits/): hits_eval.csv and tables/. The test
matches are not read here; score them afterwards with `eval_hits.py redetect` and `score`.
"""
import argparse
import itertools
import json
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch

from badminton_analyzer.hitmodel.model import WEIGHTS, save_model
from badminton_analyzer.hitmodel.train import between_first_and_last, fit, likelihoods_of, load_rallies, score

THRESHOLDS = (0.25, 0.3, 0.35, 0.4, 0.45, 0.5)
MIN_GAPS_S = (0.2, 0.27, 0.33)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=WEIGHTS)
    parser.add_argument("--report", type=Path, default=Path("docs/results/hits_run/hit_model_training.json"))
    args = parser.parse_args()

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.time()
    train = [r for folder in args.train for r in load_rallies(folder)]
    val = load_rallies(args.val)
    matches = {r.match_id for r in train}
    if matches & {r.match_id for r in val}:
        raise SystemExit("a match is in both the training and the validation folder")
    print(f"{len(train)} training rallies from {len(matches)} matches, {len(val)} validation rallies "
          f"({time.time() - start:.0f} s, {device})", flush=True)
    net = fit(train, epochs=args.epochs, seed=args.seed, device=device, progress=lambda s: print(s, flush=True))

    rng = np.random.default_rng(1)
    middle = [c for c in (between_first_and_last(r, rng) for r in val) if c]
    whole_p, middle_p = likelihoods_of(net, val, device), likelihoods_of(net, middle, device)
    tried = [{"threshold": t, "min_gap_s": g, "whole_clips": score(val, whole_p, t, g),
              "between_first_and_last_hit": score(middle, middle_p, t, g)} for t, g in itertools.product(THRESHOLDS, MIN_GAPS_S)]
    best = max(tried, key=lambda r: r["whole_clips"]["f1"] + r["between_first_and_last_hit"]["f1"])
    save_model(net, args.out, commit=commit, seed=args.seed, epochs=args.epochs)
    args.report.write_text(json.dumps({
        "date": date.today().isoformat(), "commit": commit, "seed": args.seed, "epochs": args.epochs,
        "training_matches": sorted(matches), "training_rallies": len(train), "training_hits": sum(len(r.hits) for r in train),
        "parameters": sum(p.numel() for p in net.parameters()), "validation": best}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(best, indent=2), f"\n{args.out}: {args.out.stat().st_size / 1e6:.2f} MB, {time.time() - start:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
