"""Prepare the Kaggle upload and kernels for your account.

Usage: uv run python scripts/kaggle_prepare.py --username YOUR_KAGGLE_NAME [--smoke] [--dataset]

Writes:
- data/kaggle_upload/: a copy of the raw NYCU Professional/ videos and labels (~1.3 GB, train
  and val matches only) plus dataset-metadata.json for a private dataset. The training kernels
  rebuild their caches from these videos on Kaggle, which is far smaller to upload than the caches.
- outputs/kaggle_push/{tracknet,yolo}/: kernel script + kernel-metadata.json for `kaggle kernels push`.
See docs/training.md.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

DATASET = "badminton-nycu-professional"
KERNELS = {"tracknet": "tracknet_kernel.py", "yolo": "yolo_kernel.py"}
# GPU T4 x2: Kaggle's default GPU queue stalled for 6-9 h twice; T4 x2 started at once. Our code uses one GPU.
ACCELERATOR = "NvidiaTeslaT4"


def git(args: list[str]) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--username", required=True)
    parser.add_argument("--smoke", action="store_true", help="push the cheap 1-epoch environment check instead")
    parser.add_argument("--professional", type=Path,
                        default=Path("data/raw/nycu/TrackNetV2/TrackNetV2/Professional"))
    parser.add_argument("--upload", type=Path, default=Path("data/kaggle_upload"))
    parser.add_argument("--out", type=Path, default=Path("outputs/kaggle_push"))
    parser.add_argument("--dataset", action="store_true",
                        help="also stage the ~1.3 GB upload folder (only needed once, before `datasets create`)")
    args = parser.parse_args()

    dataset_id = f"{args.username}/{DATASET}"
    commit = git(["rev-parse", "HEAD"])
    if not git(["branch", "-r", "--contains", commit]):
        print(f"WARNING: commit {commit[:7]} is not on GitHub yet; push it before `kaggle kernels push`, "
              "or Kaggle can't check it out.", file=sys.stderr)
    if args.dataset:
        staged = args.upload / "Professional"
        if not staged.exists():
            shutil.copytree(args.professional, staged)
        (args.upload / "dataset-metadata.json").write_text(json.dumps(
            {"title": DATASET, "id": dataset_id, "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")
        size_gb = sum(f.stat().st_size for f in staged.rglob("*") if f.is_file()) / 1e9
        print(f"{args.upload} ready: {size_gb:.2f} GB  ->  {dataset_id} (private)")

    for name, code_file in KERNELS.items():
        src = Path("kaggle") / name / code_file
        dst = args.out / name
        dst.mkdir(parents=True, exist_ok=True)
        code = src.read_text(encoding="utf-8")
        code = code.replace('REF = "phase-2"', f'REF = "{commit}"', 1)
        if args.smoke:
            code = code.replace("SMOKE = False", "SMOKE = True", 1)
        (dst / code_file).write_text(code, encoding="utf-8")
        slug = f"badminton-{name}-train" + ("-smoke" if args.smoke else "")
        (dst / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{args.username}/{slug}", "title": slug, "code_file": code_file, "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": ACCELERATOR,
            "dataset_sources": [dataset_id], "competition_sources": [], "kernel_sources": [],
        }, indent=2), encoding="utf-8")
        print(f"{dst}  ->  {args.username}/{slug} (code {commit[:7]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
