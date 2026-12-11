"""Kaggle GPU kernel: fine-tune YOLOv8 as a shuttle detector (pushed with the Kaggle CLI, see docs/training.md).

Needs the private dataset with the raw NYCU Professional/ videos attached and internet on. The
YOLO image dataset is rebuilt here from the videos. Outputs land in /kaggle/working.
"""
import glob
import json
import os
import shutil
import subprocess
import sys

REPO = "https://github.com/Alb138/badminton-rally-analyzer"
REF = "phase-2"  # scripts/kaggle_prepare.py replaces this with the exact commit to train
SMOKE = False  # True: build from 2 matches and train 1 epoch, to check the Kaggle environment cheaply
EPOCHS, IMGSZ, WORKERS = 22, 1280, 4  # ~22 min/epoch on a Kaggle T4: 22 epochs fit the 12 h session limit


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"git clone -q {REPO} /kaggle/working/repo && git -C /kaggle/working/repo checkout -q {REF}")
sh("git -C /kaggle/working/repo rev-parse HEAD | tee /kaggle/working/source_commit.txt")  # recorded with the outputs
sh("pip install -q --no-deps --ignore-requires-python -e /kaggle/working/repo")
sh("pip install -q ultralytics==8.4.213")  # the version in uv.lock

# The folder holding match1, match2, ... (Kaggle may or may not keep the Professional/ level when it
# unpacks the upload). It is copied in as <root>/Professional/ so match ids read "Professional/matchN",
# as in configs/splits/nycu.json.
[match1] = glob.glob("/kaggle/input/**/match1", recursive=True)
professional = os.path.dirname(match1)
nycu_root = "/tmp/nycu_root"
os.makedirs(nycu_root, exist_ok=True)
if not os.path.exists(f"{nycu_root}/Professional"):  # a copy, not a symlink: pathlib's ** skips symlinked dirs
    shutil.copytree(professional, f"{nycu_root}/Professional")
splits = "/kaggle/working/repo/configs/splits/nycu.json"
extra = f"--epochs {EPOCHS}"
if SMOKE:
    splits = "/kaggle/working/smoke_splits.json"
    with open(splits, "w") as f:
        json.dump({"train": ["Professional/match1"], "val": ["Professional/match2"], "test": ["Test/match1"]}, f)
    extra = "--epochs 1"

sh(f"{sys.executable} /kaggle/working/repo/scripts/build_yolo_dataset.py --nycu-root {nycu_root} "
   f"--splits {splits} --out /tmp/yolo_nycu --stride 3")
sh(f"{sys.executable} /kaggle/working/repo/scripts/train_yolo.py --data /tmp/yolo_nycu/data.yaml --imgsz {IMGSZ} "
   f"--batch -1 --workers {WORKERS} --out /kaggle/working/yolo --name yolov8s {extra}")
sh("rm -rf /kaggle/working/repo")
