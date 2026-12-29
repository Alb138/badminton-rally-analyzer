"""The public page on Hugging Face Spaces: the project's app, with examples, upload limits and a shared GPU.

scripts/publish.py assembles this file, the package, the configs and the examples into the Space.
"""
import os
from pathlib import Path

import spaces  # must be imported before torch
import torch
from gradio.utils import get_upload_folder
from huggingface_hub import hf_hub_download

from badminton_analyzer import app
from badminton_analyzer.video_io import count_frames
from shared_gpu import explain_errors

CONFIG = "configs/pipeline.yaml"
OUTPUT = Path("outputs")
KEEP_S = 3600
LIMITS = app.Limits()
INTRO = ("This project finds the shuttle, both players and their shots in a video of one badminton rally, using three "
         "models trained for it. On professional matches it finds 97% of shots and names 4 in 5 of them right. Other videos are harder, "
         "and the far player's position is less exact. "
         "[How it works and how well](https://github.com/Alb138/badminton-rally-analyzer)")
CREDIT = ("Three rallies from matches none of the models trained on, chosen by length rather than by result. "
          "Footage: [NYCU Shuttlecock Trajectory Dataset](https://hackmd.io/@TUIK/rJkRW54cU).")
NOTE = (f"One rally, up to {LIMITS.max_frames // 30} seconds ({LIMITS.max_frames // 60} at 60 frames a second) and "
        f"{LIMITS.max_height}p, filmed from behind the court with all four corners in view. Uploads are deleted after about an hour. This page runs on a shared GPU with a daily "
        "limit per visitor; signing in to Hugging Face raises it.")

for name in ("tracknet_best.pt", "shot_video_best.pt"):
    if not Path("models", name).exists():
        hf_hub_download(f"{os.environ['SPACE_AUTHOR_NAME']}/badminton-rally-analyzer", name, local_dir="models")

# Loaded once, before any visitor: on the shared GPU, models are placed at startup and only used inside gpu_detect.
_, pose, _ = app.get_components(CONFIG)
if torch.cuda.is_available():
    pose.model.to("cuda")


def gpu_seconds(video_path, points, config_path) -> int:
    """Longest a clip may hold the GPU. It must fit in what is left of the visitor's day, so not much more than needed.

    Timed on the live page, drawing included: 17 s for 597 frames and 10 s for 395, at 720p. 1080p takes up to 1.4
    times as long (timed on a laptop).
    """
    return 10 + count_frames(Path(video_path), LIMITS.max_frames) // 20


gpu_detect = explain_errors(spaces.GPU(duration=gpu_seconds)(app.detect))

app.clean_regularly(OUTPUT, KEEP_S, uploads=Path(get_upload_folder()))
demo = app.build_app(CONFIG, detect_fn=gpu_detect, limits=LIMITS, examples=app.load_examples(Path("examples")),
                     intro=INTRO, example_note=CREDIT, note=NOTE, output_root=OUTPUT, keep_s=KEEP_S)

if __name__ == "__main__":
    demo.launch(max_file_size="200mb")
