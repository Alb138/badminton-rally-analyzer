"""Train a shot-type classifier on the extracted strokes (pose sequences or hitter clips).

Usage:
  python scripts/train_shots.py --data-dir STROKES --out-dir runs/shot_pose --model pose
  python scripts/train_shots.py --data-dir STROKES --out-dir runs/shot_video --model video --lr 3e-4 --batch-size 32
Writes best.pt, last.pt, config.json, metrics.csv, predictions_val.csv and predictions_test.csv.
Rerunning with the same --out-dir resumes after the last finished epoch.
"""
import argparse
import sys
from pathlib import Path

from badminton_analyzer.shotmodels.train import ShotTrainConfig, train_shots


def main() -> int:
    d = ShotTrainConfig.__dataclass_fields__
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True, help="folder of <match>.npz/.csv stroke files")
    parser.add_argument("--splits", type=Path, default=Path("configs/splits/shuttleset.json"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["pose", "video"], required=True)
    parser.add_argument("--epochs", type=int, default=d["epochs"].default)
    parser.add_argument("--batch-size", type=int, default=d["batch_size"].default)
    parser.add_argument("--lr", type=float, default=d["lr"].default)
    parser.add_argument("--weight-decay", type=float, default=d["weight_decay"].default)
    parser.add_argument("--num-workers", type=int, default=d["num_workers"].default, help="0 on Windows")
    parser.add_argument("--seed", type=int, default=d["seed"].default)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=d["amp"].default)
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=d["pretrained"].default,
                        help="Kinetics-400 weights for the video model")
    parser.add_argument("--max-items", type=int, default=None, help="at most this many strokes per split (checks)")
    parser.add_argument("--exclude", type=Path, default=None,
                        help="YAML 'match_id: reason' of matches to leave out (configs/shuttleset_excluded.yaml)")
    a = parser.parse_args()
    best = train_shots(ShotTrainConfig(a.data_dir, a.splits, a.out_dir, a.model, a.epochs, a.batch_size, a.lr,
                                       a.weight_decay, a.num_workers, a.seed, a.amp, a.device, a.pretrained,
                                       a.max_items, a.exclude))
    print(f"best checkpoint: {best}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
