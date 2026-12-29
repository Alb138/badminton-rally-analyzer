"""Time the shot classifiers (paths, pose and video) per hit on one analysed rally (the inference-speed comparison).

Usage:
  uv run python scripts/time_shot_classifiers.py VIDEO --run outputs/rally
VIDEO is the rally clip; --run is the pipeline's output folder for it (frames.parquet and shots.parquet give
the hit frames and hitters). All models classify the same hits; the time covers everything classify() does
(reading the video for the video model), not pose estimation, which the pipeline has already done.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
import torch

from badminton_analyzer.shotmodels.classifier import PathShotClassifier, PoseShotClassifier, VideoShotClassifier


def time_classifier(clf, video: Path, frames: pd.DataFrame, hits: pd.DataFrame, repeats: int):
    """(labels, median seconds per classify() call) after one warm-up call."""
    labels = clf.classify(video, frames, hits)
    times = []
    for _ in range(repeats):
        began = time.perf_counter()
        clf.classify(video, frames, hits)
        if getattr(clf, "device", None) is not None and clf.device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - began)
    return labels, statistics.median(times)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--run", type=Path, required=True, help="pipeline output folder for this video")
    parser.add_argument("--pose-weights", type=Path, default=Path("models/shot_pose_best.pt"))
    parser.add_argument("--video-weights", type=Path, default=Path("models/shot_video_best.pt"))
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--repeats", type=int, default=5)
    a = parser.parse_args()

    frames = pd.read_parquet(a.run / "frames.parquet")
    hits = pd.read_parquet(a.run / "shots.parquet")[["hit_frame", "hitter"]]
    if hits.empty:
        parser.error(f"{a.run} has no hits to classify")
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"{len(hits)} hits in {a.video.name}; {name}; median of {a.repeats} runs after a warm-up\n")
    print("| Model | ms per hit | Labels |\n| --- | --- | --- |")
    for kind, make in (("paths (on the CPU)", PathShotClassifier),
                       ("pose", lambda: PoseShotClassifier(a.pose_weights, device=str(device))),
                       ("video", lambda: VideoShotClassifier(a.video_weights, device=str(device)))):
        labels, seconds = time_classifier(make(), a.video, frames, hits, a.repeats)
        print(f"| {kind} | {1000 * seconds / len(hits):.1f} | {' '.join(labels)} |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
