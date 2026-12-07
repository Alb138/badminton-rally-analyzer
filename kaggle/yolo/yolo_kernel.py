"""Kaggle GPU kernel: fine-tune YOLOv8 as a shuttle detector (pushed with the Kaggle CLI, see docs/training.md).

Needs the private dataset with the raw NYCU Professional/ videos attached and internet on. The
YOLO image dataset is rebuilt here from the videos. Outputs land in /kaggle/working.
"""
import glob
import json
import os
import subprocess
import sys

REPO = "https://github.com/Alb138/badminton-rally-analyzer"
BRANCH = "phase-2"
SMOKE = False  # True: build from 2 matches and train 1 epoch, to check the Kaggle environment cheaply
EPOCHS, IMGSZ, WORKERS = 30, 1280, 4


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"git clone --depth 1 -b {BRANCH} {REPO} /kaggle/working/repo")
sh("pip install -q --no-deps --ignore-requires-python -e /kaggle/working/repo")
sh("pip install -q ultralytics")

[professional] = glob.glob("/kaggle/input/**/Professional", recursive=True)
nycu_root = os.path.dirname(professional)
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
