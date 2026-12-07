"""Kaggle GPU kernel: train the TrackNet-style shuttle model (pushed with the Kaggle CLI, see docs/training.md).

Needs the private dataset with the raw NYCU Professional/ videos attached and internet on. The
512x288 frame cache is rebuilt here from the videos (uploading the videos is ~1.3 GB instead of
~5.5 GB of JPEGs). Outputs land in /kaggle/working.
"""
import glob
import json
import os
import subprocess
import sys

REPO = "https://github.com/Alb138/badminton-rally-analyzer"
BRANCH = "phase-2"
SMOKE = False  # True: cache and train on 2 matches for 1 epoch, to check the Kaggle environment cheaply
EPOCHS, BATCH, WORKERS = 30, 8, 4
SMOKE_MATCHES = ["match1", "match2"]


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"git clone --depth 1 -b {BRANCH} {REPO} /kaggle/working/repo")
sh("pip install -q --no-deps --ignore-requires-python -e /kaggle/working/repo")
sh(f"{sys.executable} -c \"import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())\"")

[professional] = glob.glob("/kaggle/input/**/Professional", recursive=True)
nycu_root = os.path.dirname(professional)
splits = "/kaggle/working/repo/configs/splits/nycu.json"
args = f"--epochs {EPOCHS} --batch-size {BATCH}"
if SMOKE:
    nycu_root = "/tmp/nycu_smoke"
    os.makedirs(f"{nycu_root}/Professional", exist_ok=True)
    for match in SMOKE_MATCHES:
        os.symlink(f"{professional}/{match}", f"{nycu_root}/Professional/{match}")
    splits = "/kaggle/working/smoke_splits.json"
    with open(splits, "w") as f:
        json.dump({"train": ["Professional/match1"], "val": ["Professional/match2"], "test": ["Test/match1"]}, f)
    args = f"--epochs 1 --batch-size {BATCH} --val-rallies 1"

sh(f"{sys.executable} /kaggle/working/repo/scripts/build_frame_cache.py --nycu-root {nycu_root} "
   f"--out /tmp/nycu_512x288")
sh(f"{sys.executable} /kaggle/working/repo/scripts/train_tracknet.py --cache-root /tmp/nycu_512x288 "
   f"--splits-path {splits} --out-dir /kaggle/working/tracknet --num-workers {WORKERS} {args}")
sh("rm -rf /kaggle/working/repo")
