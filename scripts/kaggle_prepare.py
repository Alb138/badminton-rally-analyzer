"""Prepare the Kaggle upload and kernels for your account.

Usage: uv run python scripts/kaggle_prepare.py --username YOUR_KAGGLE_NAME [--smoke] [--dataset]

Writes:
- data/kaggle_upload/: a copy of the raw NYCU Professional/ videos and labels (~1.3 GB, train
  and val matches only) plus dataset-metadata.json for a private dataset. The training kernels
  rebuild their caches from these videos on Kaggle, which is far smaller to upload than the caches.
- outputs/kaggle_push/<run>/: kernel script + kernel-metadata.json for `kaggle kernels push`, pinned to the
  current commit (Phase 2: tracknet, yolo; Phase 3: strokes, shot_pose, shot_video, hits; hits_train: the same tables for the training matches).
See docs/training.md.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

DATASET = "badminton-nycu-professional"
RALLIES = "badminton-shuttleset-rallies"  # rally clips from scripts/download_rally_clips.py
# GPU T4 x2: Kaggle's default GPU queue stalled for 6-9 h twice; T4 x2 started at once. Our code uses one GPU.
ACCELERATOR = "NvidiaTeslaT4"


@dataclass(frozen=True)
class Kernel:
    code_file: str
    slug: str
    gpu: bool
    datasets: tuple[str, ...] = ()  # private datasets it reads (slugs, without the owner)
    reads: tuple[str, ...] = ()  # other kernels whose outputs it reads (slugs, without the owner)
    weights_from: tuple[str, ...] = ()  # kernels whose trained weights it reads; never the -smoke versions
    folder: str = ""  # under kaggle/, when it isn't the run's name
    train: bool = False  # sets TRAIN in the script


KERNELS = {
    "tracknet": Kernel("tracknet_kernel.py", "badminton-tracknet-train", gpu=True, datasets=(DATASET,)),
    "yolo": Kernel("yolo_kernel.py", "badminton-yolo-train", gpu=True, datasets=(DATASET,)),
    # YouTube blocks downloads from Kaggle, so the rally clips come from a private dataset uploaded from Wi-Fi.
    "strokes": Kernel("strokes_kernel.py", "badminton-shuttleset-strokes", gpu=True, datasets=(RALLIES,)),
    "shot_pose": Kernel("shot_pose_kernel.py", "badminton-shot-pose-train", gpu=True,
                        reads=("badminton-shuttleset-strokes",)),
    "shot_video": Kernel("shot_video_kernel.py", "badminton-shot-video-train", gpu=True,
                         reads=("badminton-shuttleset-strokes",)),
    "hits": Kernel("hits_kernel.py", "badminton-hit-eval", gpu=True, datasets=(RALLIES,),
                   weights_from=("badminton-tracknet-train",)),
    "hits_train": Kernel("hits_kernel.py", "badminton-hit-train-tables", gpu=True, datasets=(RALLIES,),
                         weights_from=("badminton-tracknet-train",), folder="hits", train=True),
}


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
    parser.add_argument("--kernels", nargs="*", choices=list(KERNELS), help="only these runs (default: all)")
    parser.add_argument("--rallies-dataset", action="store_true",
                        help="write the private dataset metadata into --rallies-upload (nothing is copied)")
    parser.add_argument("--rallies-upload", type=Path, default=Path("data/rally_upload"),
                        help="holds rally_clips/ (the download folder, moved in) and the dataset metadata")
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

    if args.rallies_dataset:
        # Kaggle unpacks each uploaded folder without its own level, so the match folders go one level down,
        # inside rally_clips/; uploaded directly, every match's clips would land in one place.
        clips = args.rallies_upload / "rally_clips"
        if not (clips / "rally_manifest.csv").exists():
            parser.error(f"expected {clips}/rally_manifest.csv; move the finished download folder there first "
                         f"(e.g. move data/rally_clips {clips}), it's a rename, not a copy")
        (args.rallies_upload / "dataset-metadata.json").write_text(json.dumps(
            {"title": RALLIES, "id": f"{args.username}/{RALLIES}", "licenses": [{"name": "other"}]}, indent=2),
            encoding="utf-8")
        size_gb = sum(f.stat().st_size for f in clips.rglob("*") if f.is_file()) / 1e9
        print(f"{args.rallies_upload} ready: {size_gb:.2f} GB  ->  {args.username}/{RALLIES} (private); upload: "
              f"kaggle datasets create -p {args.rallies_upload} --dir-mode zip")
    suffix = "-smoke" if args.smoke else ""
    for name in args.kernels or list(KERNELS):
        k = KERNELS[name]
        dst = args.out / name
        dst.mkdir(parents=True, exist_ok=True)
        code = (Path("kaggle") / (k.folder or name) / k.code_file).read_text(encoding="utf-8")
        code = re.sub(r'^REF = "[^"]*"', f'REF = "{commit}"', code, count=1, flags=re.M)
        if k.train:
            code = code.replace("\nTRAIN = False", "\nTRAIN = True", 1)
        if args.smoke:
            code = code.replace("SMOKE = False", "SMOKE = True", 1)
        (dst / k.code_file).write_text(code, encoding="utf-8")
        slug = k.slug + suffix
        meta = {
            "id": f"{args.username}/{slug}", "title": slug, "code_file": k.code_file, "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": k.gpu, "enable_internet": True,
            "dataset_sources": [f"{args.username}/{d}" for d in k.datasets], "competition_sources": [],
            "kernel_sources": [f"{args.username}/{r}{suffix}" for r in k.reads]
            + [f"{args.username}/{w}" for w in k.weights_from],
        }
        if k.gpu:
            meta["machine_shape"] = ACCELERATOR
        (dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        gpu = f" --accelerator {ACCELERATOR}" if k.gpu else ""
        print(f"{dst}  ->  {args.username}/{slug} (code {commit[:7]}); push: kaggle kernels push -p {dst}{gpu}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
