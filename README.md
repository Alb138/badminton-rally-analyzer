# Badminton Rally Analyzer

![A rally with the shuttle, both players and the shots marked](docs/demo.gif)

**[Open the dashboard](https://alb138-badminton-rally-analyzer-dashboardapp-0jcbo0.streamlit.app/)** · [Read the short write-up](docs/writeup.md) · [Get the trained models](https://huggingface.co/Alb138/badminton-rally-analyzer)

The dashboard plays three rallies with live statistics beside the video, replays twelve whole matches rally by rally on a drawn court, and shows how 27 professional players play. It goes to sleep when nobody visits; if so, click the button to wake it and wait a moment.

Give the pipeline a singles rally clip and get back an annotated video showing the shuttle's path, the players' skeletons, a label on each shot and a top-down court view, plus a one-page report on how each player moved and which shots were found. Behind the demo are two model comparisons: a single-frame detector against a multi-frame tracker for the shuttle, and three ways to recognize a shot: from the hitter's pose, from video of the hitter, or from how the shuttle and both players move.

How it works:
- The pipeline tracks the shuttle with this project's own TrackNet-style model, which won the tracking comparison below.
- Players come from YOLOv8-pose, run on frames 1280 pixels wide.
- Each hit gets one of 8 shot types from a small model that reads the tracked movement, which won the shot recognition comparison below.

Design: [`docs/specs/2026-11-15-badminton-analyzer-design.md`](docs/specs/2026-11-15-badminton-analyzer-design.md).

## The rally report

![Rally report for one 13-second rally](docs/results/rally_report_example.png)

This one is from a test match the shuttle tracker never trained on. The report leads with movement because player positions are the more reliable part. It only ever counts shots as "found", since the pipeline can still miss one (see hit detection below), and it warns when a player was missed so often that the distance is probably too low. Distances are estimates: there are no labels to check them against frame by frame.

Positions were checked against ShuttleSet's hand labels at 4,808 hits in 6 held-out matches:

| Player | Found | Median error when found | Found and within 1 m |
| --- | --- | --- | --- |
| Near | 100.0% | 0.49 m | 92.8% |
| Far | 99.1% | 0.84 m | 67.3% |

The far player is found almost as reliably as the near one but placed less exactly, typically 0.75 m further from the camera than the label. Part of that gap is a difference in definition: the labels usually mark one foot, the pipeline the midpoint between the ankles. Details: [`docs/results/positions.md`](docs/results/positions.md).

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

## Shot recognition results

Three models classify a hit into 8 shot types (serve, net shot, smash, lob, clear, drive, drop, push/rush). They use ShuttleSet's labelled strokes, cut from the YouTube broadcasts of 40 professional matches (about 30,000 strokes): 28 matches for training, 6 for picking the models and 6 held-out test matches for the final score (4,448 strokes).

| Model | Test macro-F1 | Test accuracy | Time per hit |
| --- | --- | --- | --- |
| **Paths: small network on the shuttle's and both players' movement** | **0.850** | **0.872** | about 2 ms |
| Video: R(2+1)D-18 on crops of the hitter (Kinetics pre-trained) | 0.746 | 0.788 | 160-370 ms |
| Pose: transformer on the hitter's 17 keypoints | 0.669 | 0.685 | 3-6 ms |
| Always the most common shot (net shot) | 0.062 | 0.332 | – |

Macro-F1 counts all 8 shot types equally. Times are on an RTX 3050 laptop GPU, or its processor for the paths model.

The smallest model wins, on every test match: 1 MB against 125 MB for the video model. What separates most shots is where the shuttle goes next, and crops that follow the hitter lose sight of it. The biggest gains are where that matters: clears go from 0.78 to 0.98 in F1 and push/rush from 0.46 to 0.67. Adding the video model's opinion to it made the validation score worse, so the pipeline uses the paths model alone.

What it still mixes up is push/rush with lob (190 of 515 push/rush shots are called a lob), and drive with several others.

These scores use ShuttleSet's labelled hit times and hitters. In the full pipeline, a second model finds the hits first (next section). At those hits 87% of names are right too, so of all labelled shots, 86% are both found and named right.

Two training matches were left out because their YouTube video doesn't line up with the labels ([`configs/shuttleset_excluded.yaml`](configs/shuttleset_excluded.yaml)). Per-class scores, confusion matrices and notes: [`docs/results/shots.md`](docs/results/shots.md).

## Hit detection results

A small model (0.6 MB, trained on 22,699 labelled hits from 28 matches) looks at the tracked shuttle's path and both players' boxes and arms, and says when each player hits. Scored against ShuttleSet's 4,956 labelled hits in the same 6 test matches (485 rallies), with a ±5 frame tolerance:

| Version | Precision | Recall | F1 | Smashes found | Hitter side right |
| --- | --- | --- | --- | --- | --- |
| Rule: sharp turns of the shuttle | 0.915 | 0.597 | 0.722 | 26% | 0.912 |
| Rule: turns and jumps in speed, tuned | 0.891 | 0.854 | 0.872 | 86% | 0.919 |
| **Trained model** | **0.975** | **0.973** | **0.974** | **99%** | **0.996** |

The first rule missed most smashes: a smash sends a falling shuttle further down, much faster but with hardly a turn. The first shot of a rally is still the hardest (recall 0.90), because the shuttle often isn't tracked yet.

The model was checked for a shortcut: ShuttleSet's clips start and end at a set time from the first and last labelled hit, so it is trained on randomly cut clips. All of this is broadcast footage of professionals; other videos will be harder. Details: [`docs/results/hits.md`](docs/results/hits.md).

## What the labels show: how professional singles is won

ShuttleSet's hand labels of 44 professional matches (36,483 strokes in 3,683 rallies) answer a few questions on their own, with 95% intervals from resampling whole matches:
- **Most rallies end in an error.** About a third end in a winner; nearly all the others go out, into the net or short of it. In men's singles, only smashes and push/rush shots win more rallies outright than they lose by the hitter's error.
- **Most of the match winner's margin comes from the loser's errors:** 87.5% [64.6, 115.8] in men's singles. That isn't clearly more than the 65% of rallies that end in an error anyway, but in 14 of 33 matches the loser hit more outright winners than the winner did. The labels don't separate forced from unforced errors.
- **Serving gives no clear edge:** the server wins 49.9% [48.1, 51.8] of men's rallies. The server is nearly always whoever won the previous rally, so there is no sign that winning one rally makes winning the next more likely.

Questions, charts, data checks and limits: [`docs/results/shuttleset_analysis.md`](docs/results/shuttleset_analysis.md).

The [dashboard](https://alb138-badminton-rally-analyzer-dashboardapp-0jcbo0.streamlit.app/) opens on a rally video with its analysis beside it, replays twelve whole matches from the tracked data, and has these players and matches to explore on a third page. To run it yourself (no model weights or GPU needed):

```bash
uv run streamlit run dashboard/app.py
```

## Pipeline

```
rally.mp4
  ├─ shuttle tracker ────────► shuttle (x, y, visible) per frame
  ├─ YOLOv8-pose ────────────► keypoints for the 2 on-court players (filtered by court area)
  ├─ court homography ───────► player feet + hit points in court coordinates (metres)
  │   (4 clicked corners)
  ├─ hit detection ──────────► hit frames and who hit (trained on the shuttle's path and both players)
  ├─ shot classifier ────────► shot type per hit
  ├─ stats ──────────────────► rally summary (JSON) and report.png
  └─ renderer ───────────────► annotated.mp4
```

Every stage reads and writes two tables defined in `src/badminton_analyzer/schema.py`: a per-frame table and a per-shot table. That's why a stage can be swapped (for example, a new tracker in Phase 2) without touching the others.

## Setup

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). PyTorch is installed with CUDA 12.8 wheels.

```bash
uv sync --extra dev --extra tracknetv3
```

**Trained weights** (45 MB, from [Hugging Face](https://huggingface.co/Alb138/badminton-rally-analyzer)):

```bash
uv run hf download Alb138/badminton-rally-analyzer tracknet_best.pt --local-dir models
```

The hit and shot models are small enough to come with the code.

To train them yourself instead, see [`docs/training.md`](docs/training.md). To run without the shot model, set `shots: {kind: unknown}` in `configs/pipeline.yaml`, which labels every shot `unknown`.

**TrackNetV3** (pretrained reference tracker, optional):

```bash
git clone https://github.com/qaz812345/TrackNetV3 third_party/TrackNetV3   # tested at commit 6eda442
# Download the checkpoints linked in its README and unzip them so that
# third_party/TrackNetV3/ckpts/TrackNet_best.pt and InpaintNet_best.pt exist.
```

The YOLOv8-pose weights download automatically to `third_party/weights/` on first use.

**Data** (not committed; see [`docs/data_audit.md`](docs/data_audit.md) for what's in it):
- NYCU Shuttlecock Trajectory Dataset: download `TrackNetV2.zip` from the [dataset page](https://hackmd.io/@TUIK/rJkRW54cU) (needs a browser) and unzip it into `data/raw/nycu/`.
- ShuttleSet: extract the `ShuttleSet/` folder of [CoachAI-Projects](https://github.com/wywyWang/CoachAI-Projects) into `data/raw/shuttleset/`. The results here use commit `fa30834`, its last ShuttleSet change.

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

Outputs: `annotated.mp4`, `report.png`, `stats.json`, `frames.parquet`, `shots.parquet`.

Or use the app, where you pick a clip and click the corners on a picture. There is a [version online](https://huggingface.co/spaces/Alb138/badminton-rally-analyzer) for clips of up to 20 seconds; on your own computer it has no such limits:

```bash
uv run python -m badminton_analyzer.app
```

Input assumptions: one singles rally per clip, filmed from behind or above a baseline with all four outer court corners in view.

To regenerate the ShuttleSet analysis page and its charts (needs only the labels in `data/raw/shuttleset/`, runs in seconds):

```bash
uv run python scripts/shuttleset_analysis.py
uv run python scripts/build_dashboard_data.py   # the tables behind the dashboard's "Pro players"
```

To rebuild the example rallies and the GIF above, and to publish the online version of the app and the weights under your own account:

```bash
uv run python scripts/make_examples.py
uv run python scripts/build_dashboard_rallies.py            # the same rallies for the dashboard
uv run python scripts/build_dashboard_matches.py --tables RUN/val RUN/test   # the dashboard's full matches, from the saved tables of eval_hits.py
uv run python scripts/publish.py weights --user YOUR_NAME   # after `uv run hf auth login`
uv run python scripts/publish.py space --user YOUR_NAME     # downloads the weights when it starts, so publish them first
```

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
- **torchvision R(2+1)D-18** (Tran et al., CVPR 2018): the video model's architecture and its Kinetics-400 pre-trained weights.

## License

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0-only), matching the AGPL-3.0 licence of Ultralytics YOLOv8, which it depends on. The datasets keep their own terms and are not redistributed here, with two exceptions: three short example rallies from the NYCU test matches, shown with credit in the demo GIF and on the public pages (`dashboard/static/rallies`), and the tables in `dashboard/data`, which are derived from ShuttleSet's labels and come with its [MIT licence](dashboard/data/LICENSE-ShuttleSet.txt).
