# Badminton Rally Analyzer

Upload a singles rally clip and get back an annotated video showing the shuttle's path, the players' skeletons, a label on each shot and a top-down court view, plus rally stats like rally length, shot counts and distance covered. Behind the demo are two model comparisons: a single-frame detector against a multi-frame tracker for the shuttle, and a pose-based model against a video-based model for recognizing shots.

**Status:** Phase 2 done.
- The pipeline tracks the shuttle with this project's own TrackNet-style model, which won the tracking comparison below.
- Players come from YOLOv8-pose.
- Shot types show as `unknown` until shot recognition (Phase 3).

Design: [`docs/specs/2026-11-15-badminton-analyzer-design.md`](docs/specs/2026-11-15-badminton-analyzer-design.md).

## Shuttle tracking results

All three trackers are scored identically, using TrackNetV3's per-frame rules and tolerance (10 px at 1280×720). The test data is the NYCU dataset's official test matches (broadcast) and its amateur matches.

Unlike TrackNetV3's published evaluation (F1 98.56%), we use the original labels and every frame of each rally. So the numbers compare the three trackers fairly with each other, not with the paper. Speed is measured end to end on an RTX 3050 Laptop GPU.

| Tracker | Broadcast F1 | Amateur F1 | Speed |
| --- | --- | --- | --- |
| **TrackNet-style, multi-frame (ours, from scratch)** | **0.937** | 0.917 | 41 fps |
| TrackNetV3, pretrained reference | 0.932 | 0.945* | 5 fps |
| YOLOv8s, single-frame (ours, fine-tuned) | 0.785 | 0.113 | 34 fps |

\*TrackNetV3's training data most likely included the amateur matches.

Our multi-frame model matches the pretrained TrackNetV3 on broadcast footage (the 0.005 gap is within noise) while running about 8× faster. It also holds up on amateur footage it never saw in training.

The single-frame YOLO does worse, for two reasons:
- **One fixed spot in one broadcast venue:** most of its broadcast errors come from a single match, where it mistakes that spot for the shuttle. Without that match it scores 0.883.
- **A new venue:** it collapses on the amateur footage.

The models also differ in architecture, input resolution and training data, so this doesn't isolate "multi-frame" as the cause.

Full tables, per-match scores, error breakdown and caveats: [`docs/results/tracking.md`](docs/results/tracking.md). How the models were trained (Kaggle, free tier): [`docs/training.md`](docs/training.md).

## Pipeline

```
rally.mp4
  ├─ shuttle tracker ────────► shuttle (x, y, visible) per frame
  ├─ YOLOv8-pose ────────────► keypoints for the 2 on-court players (filtered by court area)
  ├─ court homography ───────► player feet + hit points in court coordinates (metres)
  │   (4 clicked corners)
  ├─ hit detection ──────────► hit frames (shuttle direction change next to a player)
  ├─ shot classifier ────────► shot type per hit
  ├─ stats ──────────────────► rally summary (JSON)
  └─ renderer ───────────────► annotated.mp4
```

Every stage reads and writes two tables defined in `src/badminton_analyzer/schema.py`: a per-frame table and a per-shot table. That's why a stage can be swapped (for example, a new tracker in Phase 2) without touching the others.

## Setup

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). PyTorch is installed with CUDA 12.8 wheels.

```bash
uv sync --extra dev --extra tracknetv3
```

**Shuttle tracker weights:** the pipeline expects `models/tracknet_best.pt` (about 45 MB, not committed). Train it with [`docs/training.md`](docs/training.md). Or switch `configs/pipeline.yaml` back to the pretrained TrackNetV3 section, which is commented there.

**TrackNetV3** (pretrained reference tracker, optional):

```bash
git clone https://github.com/qaz812345/TrackNetV3 third_party/TrackNetV3   # tested at commit 6eda442
# Download the checkpoints linked in its README and unzip them so that
# third_party/TrackNetV3/ckpts/TrackNet_best.pt and InpaintNet_best.pt exist.
```

The YOLOv8-pose weights download automatically to `third_party/weights/` on first use.

**Data** (not committed; see [`docs/data_audit.md`](docs/data_audit.md) for what's in it):
- NYCU Shuttlecock Trajectory Dataset: download `TrackNetV2.zip` from the [dataset page](https://hackmd.io/@TUIK/rJkRW54cU) (needs a browser) and unzip it into `data/raw/nycu/`.
- ShuttleSet: extract the `ShuttleSet/` folder of [CoachAI-Projects](https://github.com/wywyWang/CoachAI-Projects) into `data/raw/shuttleset/`.

Then:

```bash
uv run python scripts/audit_data.py   # writes docs/data_audit.md and checks the committed configs/splits/*.json
# (add --write-splits only to deliberately regenerate the split files)
```

## Usage

The court needs four clicked corners (the outer doubles corners) on a frame that shows the main court view:

```bash
uv run python scripts/calibrate_court.py rally.mp4 --out cal.json --frame 100
uv run badminton-analyze rally.mp4 --calib cal.json --out outputs/rally
```

Outputs: `annotated.mp4`, `stats.json`, `frames.parquet`, `shots.parquet`.

Or use the local app (upload, pick a calibration frame, click the corners, Analyze):

```bash
uv run python -m badminton_analyzer.app
```

Input assumptions: one singles rally per clip, filmed from behind or above a baseline with all four outer court corners in view.

## Tests

```bash
uv run pytest
```

## Credits

- **NYCU Shuttlecock Trajectory Dataset**: per-frame shuttle labels used for tracking ([dataset page](https://hackmd.io/@TUIK/rJkRW54cU)).
- **ShuttleSet** (Wang et al., KDD 2023): stroke-level annotations of professional singles matches ([paper](https://arxiv.org/abs/2306.04948), [code](https://github.com/wywyWang/CoachAI-Projects)).
- **TrackNetV3** (MIT): pretrained shuttle tracker and checkpoints, used as the Phase 1 tracker and the Phase 2 reference ([repo](https://github.com/qaz812345/TrackNetV3), commit `6eda442`).
- **TrackNetV2** (Sun et al., 2020): the architecture and loss this project's own tracking model follows.
- **Ultralytics YOLOv8**: pose estimation and detection (AGPL-3.0).

## License

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0-only), matching the AGPL-3.0 licence of Ultralytics YOLOv8, which it depends on. The datasets keep their own terms and are not redistributed here.
