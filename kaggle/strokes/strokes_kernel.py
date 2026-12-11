"""Kaggle GPU kernel: extract hitter pose sequences and hitter clips for every labelled ShuttleSet stroke.

Reads the videos kernel's output (kernel_sources) and writes /kaggle/working/strokes/<match>.npz/.csv
plus extract_report.csv. Pushed with the Kaggle CLI.
"""
import glob
import os
import subprocess
import sys

REPO = "https://github.com/Alb138/badminton-rally-analyzer"
REF = "main"  # scripts/kaggle_prepare.py replaces this with the exact commit to run
SMOKE = False  # True: reads the smoke videos run (2 matches)
ANNOTATIONS = "https://codeload.github.com/wywyWang/CoachAI-Projects/tar.gz/main"
BATCH = 32


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"git clone -q {REPO} /kaggle/working/repo && git -C /kaggle/working/repo checkout -q {REF}")
sh("git -C /kaggle/working/repo rev-parse HEAD | tee /kaggle/working/source_commit.txt")
sh("pip install -q --no-deps --ignore-requires-python -e /kaggle/working/repo")
sh("pip install -q ultralytics==8.4.213")  # the version in uv.lock
sh(f"{sys.executable} -c \"import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())\"")
sh(f"mkdir -p /tmp/shuttleset && curl -sL {ANNOTATIONS} | tar xz -C /tmp/shuttleset --strip-components=2 "
   "--wildcards '*/ShuttleSet/*'")

[report] = glob.glob("/kaggle/input/**/videos_report.csv", recursive=True)
videos = os.path.join(os.path.dirname(report), "videos")
sh(f"{sys.executable} /kaggle/working/repo/scripts/extract_strokes.py --videos '{videos}' --report '{report}' "
   f"--annotations /tmp/shuttleset/set --splits /kaggle/working/repo/configs/splits/shuttleset.json "
   f"--class-map /kaggle/working/repo/configs/shot_classes.yaml --out /kaggle/working/strokes --batch {BATCH}")
sh("rm -rf /kaggle/working/repo")
