"""Kaggle CPU kernel: download the ShuttleSet match videos from YouTube (pushed with the Kaggle CLI).

No GPU, internet on. Fetches the ShuttleSet labels from the CoachAI-Projects repo, downloads each
usable match at 720p into /kaggle/working/videos and writes videos_report.csv (fps/length checks).
"""
import subprocess
import sys

REPO = "https://github.com/Alb138/badminton-rally-analyzer"
REF = "main"  # scripts/kaggle_prepare.py replaces this with the exact commit to run
SMOKE = False  # True: only 2 matches, to check downloads still work
ANNOTATIONS = "https://codeload.github.com/wywyWang/CoachAI-Projects/tar.gz/main"


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"git clone -q {REPO} /kaggle/working/repo && git -C /kaggle/working/repo checkout -q {REF}")
sh("git -C /kaggle/working/repo rev-parse HEAD | tee /kaggle/working/source_commit.txt")
sh("pip install -q --no-deps --ignore-requires-python -e /kaggle/working/repo")
sh("pip install -q -U yt-dlp")
sh(f"mkdir -p /tmp/shuttleset && curl -sL {ANNOTATIONS} | tar xz -C /tmp/shuttleset --strip-components=2 "
   "--wildcards '*/ShuttleSet/*'")
limit = "--limit 2" if SMOKE else ""
sh(f"{sys.executable} /kaggle/working/repo/scripts/download_shuttleset_videos.py --annotations /tmp/shuttleset/set "
   f"--splits /kaggle/working/repo/configs/splits/shuttleset.json --out /kaggle/working/videos "
   f"--report /kaggle/working/videos_report.csv {limit}")
sh("rm -rf /kaggle/working/repo")
