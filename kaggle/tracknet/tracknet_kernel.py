"""Kaggle GPU kernel: train the TrackNet-style shuttle model (pushed with the Kaggle CLI, see docs/training.md).

Needs the private dataset with the raw NYCU Professional/ videos attached and internet on. The
512x288 frame cache is rebuilt here from the videos (uploading the videos is ~1.3 GB instead of
~5.5 GB of JPEGs). Outputs land in /kaggle/working.
"""
import glob
import json
import os
import shutil
import subprocess
import sys

REPO = "https://github.com/Alb138/badminton-rally-analyzer"
REF = "phase-2"  # scripts/kaggle_prepare.py replaces this with the exact commit to train
SMOKE = False  # True: cache and train on 2 matches for 1 epoch, to check the Kaggle environment cheaply
EPOCHS, BATCH, WORKERS = 8, 8, 4  # ~61 min/epoch on a Kaggle T4: 8 epochs fit the 12 h session limit
SMOKE_MATCHES = ["match1", "match2"]


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"git clone -q {REPO} /kaggle/working/repo && git -C /kaggle/working/repo checkout -q {REF}")
sh("git -C /kaggle/working/repo rev-parse HEAD | tee /kaggle/working/source_commit.txt")  # recorded with the outputs
sh("pip install -q --no-deps --ignore-requires-python -e /kaggle/working/repo")
sh(f"{sys.executable} -c \"import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())\"")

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
args = f"--epochs {EPOCHS} --batch-size {BATCH}"
if SMOKE:
    nycu_root = "/tmp/nycu_smoke"
    os.makedirs(f"{nycu_root}/Professional", exist_ok=True)
    for match in SMOKE_MATCHES:
        shutil.copytree(f"{professional}/{match}", f"{nycu_root}/Professional/{match}")
    splits = "/kaggle/working/smoke_splits.json"
    with open(splits, "w") as f:
        json.dump({"train": ["Professional/match1"], "val": ["Professional/match2"], "test": ["Test/match1"]}, f)
    args = f"--epochs 1 --batch-size {BATCH} --val-rallies 1"

sh(f"{sys.executable} /kaggle/working/repo/scripts/build_frame_cache.py --nycu-root {nycu_root} "
   f"--out /tmp/nycu_512x288")
sh(f"{sys.executable} /kaggle/working/repo/scripts/train_tracknet.py --cache-root /tmp/nycu_512x288 "
   f"--splits-path {splits} --out-dir /kaggle/working/tracknet --num-workers {WORKERS} {args}")
sh("rm -rf /kaggle/working/repo")
