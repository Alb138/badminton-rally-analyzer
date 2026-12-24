"""Kaggle GPU kernel: extract hitter pose sequences and hitter clips for every labelled ShuttleSet stroke.

Reads the private rally-clip dataset (uploaded from scripts/download_rally_clips.py; YouTube blocks
downloads from Kaggle) and writes /kaggle/working/strokes/<match>.npz/.csv plus extract_report.csv.
Pushed with the Kaggle CLI.
"""
import json
import shlex
import subprocess
import sys

REPO = "https://github.com/Alb138/badminton-rally-analyzer"
REF = "main"  # scripts/kaggle_prepare.py replaces this with the exact commit to run
SMOKE = False  # True: one match per split, to check the run (and time it) cheaply
ANNOTATIONS = "https://codeload.github.com/wywyWang/CoachAI-Projects/tar.gz/fa308346520b23a96d34827678ffa58d107e31b8"  # last ShuttleSet change, 2023-08-06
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

# Find the manifest and point every row at its clip, whatever folder layout Kaggle unpacked.
sh(f"""{sys.executable} - <<'EOF'
import glob, pandas as pd
from badminton_analyzer.strokes.rallies import resolve_clip_paths
[manifest] = glob.glob("/kaggle/input/**/rally_manifest.csv", recursive=True)
m = resolve_clip_paths(pd.read_csv(manifest), ["/kaggle/input"])
print("clips found:", (m["status"] == "ok").sum(), "of", len(m))
m.to_csv("/tmp/rally_manifest.csv", index=False)
EOF""")
only = ""
if SMOKE:  # one match per split, so the training smoke runs downstream have a val and a test match
    import pandas as pd

    have = set(pd.read_csv("/tmp/rally_manifest.csv")["match_id"])
    with open("/kaggle/working/repo/configs/splits/shuttleset.json", encoding="utf-8") as f:
        splits = json.load(f)
    only = "--matches " + " ".join(shlex.quote(sorted(set(splits[s]) & have)[0]) for s in ("train", "val", "test"))
sh(f"{sys.executable} /kaggle/working/repo/scripts/extract_strokes.py --clips-manifest /tmp/rally_manifest.csv "
   f"--annotations /tmp/shuttleset/set --splits /kaggle/working/repo/configs/splits/shuttleset.json "
   f"--class-map /kaggle/working/repo/configs/shot_classes.yaml --out /kaggle/working/strokes --batch {BATCH} {only}")
sh("rm -rf /kaggle/working/repo")
