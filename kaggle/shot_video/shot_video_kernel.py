"""Kaggle GPU kernel: train the video shot classifier on the extracted strokes (pushed with the Kaggle CLI).

Reads the strokes run's output (kernel source badminton-shuttleset-strokes) and writes /kaggle/working/run:
best.pt, last.pt, config.json, metrics.csv, predictions_val.csv, predictions_test.csv.
"""
import glob
import json
import os
import shlex
import subprocess
import sys

REPO = "https://github.com/Alb138/badminton-rally-analyzer"
REF = "main"  # scripts/kaggle_prepare.py replaces this with the exact commit to train
SMOKE = False  # True: 1 epoch on at most 2000 strokes per split, to check the run and time an epoch
MODEL = "video"
EPOCHS, BATCH, LR, WORKERS = 12, 32, 1e-4, 4  # epochs sized from the smoke run's 1-epoch timing


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"git clone -q {REPO} /kaggle/working/repo && git -C /kaggle/working/repo checkout -q {REF}")
sh("git -C /kaggle/working/repo rev-parse HEAD | tee /kaggle/working/source_commit.txt")
sh("pip install -q --no-deps --ignore-requires-python -e /kaggle/working/repo")
sh(f"{sys.executable} -c \"import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())\"")

[report] = glob.glob("/kaggle/input/**/extract_report.csv", recursive=True)
strokes = os.path.dirname(report)
splits = "/kaggle/working/repo/configs/splits/shuttleset.json"
args = f"--epochs {EPOCHS}"
if SMOKE:  # the strokes smoke run extracted one match per split
    with open(splits, encoding="utf-8") as f:
        full = json.load(f)
    have = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(f"{strokes}/*.npz")}
    splits = "/kaggle/working/smoke_splits.json"
    with open(splits, "w", encoding="utf-8") as f:
        json.dump({name: sorted(set(ids) & have) for name, ids in full.items()}, f)
    args = "--epochs 1 --max-items 2000"
sh(f"{sys.executable} /kaggle/working/repo/scripts/train_shots.py --data-dir {shlex.quote(strokes)} --splits {splits} "
   f"--out-dir /kaggle/working/run --model {MODEL} --batch-size {BATCH} --lr {LR} --num-workers {WORKERS} {args} "
   f"--exclude /kaggle/working/repo/configs/shuttleset_excluded.yaml")
sh("rm -rf /kaggle/working/repo")
