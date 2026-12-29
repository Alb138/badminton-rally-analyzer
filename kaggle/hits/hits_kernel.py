"""Kaggle GPU kernel: evaluate hit detection on the validation and test matches' rally clips (pushed with the Kaggle CLI).

Reads the private rally-clip dataset and the Phase 2 TrackNet training run's output (its best.pt, checked
against the hash of the reported weights). For each split (or half of the training matches), on its own GPU, it writes hits_eval.csv, hits_run.json
and tables.tar (every rally's frames table, for trying other hit rules without a GPU) into /kaggle/working/<part>/.
"""
import glob
import hashlib
import json
import os
import shlex
import subprocess
import sys

REPO = "https://github.com/Alb138/badminton-rally-analyzer"
REF = "main"  # scripts/kaggle_prepare.py replaces this with the exact commit to run
SMOKE = False  # True: 3 rallies of one match per split
TRAIN = False  # True: the training matches, shared between the two GPUs, instead of validation and test
TRACKNET_SHA256 = "fe5de428c59a23943e0eca1649c2fdcedbd6a2b5ef520e60dc13f1e019419307"  # models/tracknet_best.pt
ANNOTATIONS = "https://codeload.github.com/wywyWang/CoachAI-Projects/tar.gz/fa308346520b23a96d34827678ffa58d107e31b8"  # last ShuttleSet change, 2023-08-06


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


sh(f"git clone -q {REPO} /kaggle/working/repo && git -C /kaggle/working/repo checkout -q {REF}")
sh("git -C /kaggle/working/repo rev-parse HEAD | tee /kaggle/working/source_commit.txt")
sh("pip install -q --no-deps --ignore-requires-python -e /kaggle/working/repo")
sh("pip install -q ultralytics==8.4.213")  # the version in uv.lock
sh(f"{sys.executable} -c \"import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())\"")
sh(f"mkdir -p /tmp/shuttleset && curl -sL {ANNOTATIONS} | tar xz -C /tmp/shuttleset --strip-components=2 "
   "--wildcards '*/ShuttleSet/*'")

weights = [p for p in glob.glob("/kaggle/input/**/*.pt", recursive=True) if sha256(p) == TRACKNET_SHA256]
if not weights:
    sys.exit("the reported TrackNet weights (sha256 fe5de428...) are not among the attached inputs")
print("TrackNet weights:", weights[0], flush=True)
# Downloaded once, here: the two runs would otherwise write the same file at the same time.
sh(f"cd /tmp && {sys.executable} -c \"from ultralytics import YOLO; YOLO('yolov8m-pose.pt')\" && ls -l /tmp/yolov8m-pose.pt")

sh(f"""{sys.executable} - <<'EOF'
import glob, pandas as pd
from badminton_analyzer.strokes.rallies import resolve_clip_paths
[manifest] = glob.glob("/kaggle/input/**/rally_manifest.csv", recursive=True)
m = resolve_clip_paths(pd.read_csv(manifest), ["/kaggle/input"])
print("clips found:", (m["status"] == "ok").sum(), "of", len(m))
m.to_csv("/tmp/rally_manifest.csv", index=False)
EOF""")
repo = "/kaggle/working/repo"
with open(f"{repo}/configs/splits/shuttleset.json", encoding="utf-8") as f:
    splits = json.load(f)
if TRAIN:
    left_out = "--exclude configs/shuttleset_excluded.yaml"
    parts = {"train_1": ("train", f"--share 1/2 {left_out}"), "train_2": ("train", f"--share 2/2 {left_out}")}
else:
    parts = {"val": ("val", ""), "test": ("test", "")}
runs = {}
for gpu, (part, (split, choose)) in enumerate(parts.items()):  # one GPU each on Kaggle's T4 x2
    out = f"/kaggle/working/{part}"
    os.makedirs(out)
    only = f" {choose}" + (f" --limit-rallies 3 --matches {shlex.quote(sorted(splits[split])[0])}" if SMOKE and not TRAIN else
                           " --limit-rallies 1" if SMOKE else "")
    cmd = (f"cd {repo} && {sys.executable} scripts/eval_hits.py run --split {split} --clips-manifest /tmp/rally_manifest.csv "
           f"--annotations /tmp/shuttleset/set --tracker-weights {shlex.quote(weights[0])} --pose-weights /tmp/yolov8m-pose.pt "
           f"--out {out}/hits_eval.csv --tables /tmp/tables/{part}{only} && tar cf {out}/tables.tar -C /tmp/tables/{part} .")
    print("+", cmd, flush=True)
    runs[part] = subprocess.Popen(cmd, shell=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
failed = [part for part, run in runs.items() if run.wait() != 0]  # both finish, even if one fails
sh(f"rm -rf {repo}")
if failed:
    sys.exit(f"failed: {failed}")
