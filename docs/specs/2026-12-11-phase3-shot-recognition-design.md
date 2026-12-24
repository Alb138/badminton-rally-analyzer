# Phase 3: Shot Recognition: Design

Parent design: `2026-11-15-badminton-analyzer-design.md` (Goals: Comparison 2; Phases: 3).

## Intent
Give each detected hit a shot type, so the annotated video and stats say "smash", "clear" and so on instead of `unknown`.

Do it as a fair, honestly reported comparison of two approaches:
- a **pose-sequence model**: the hitter's skeleton over time
- a **video-clip model**: pixels around the hitter over time

Also measure the Phase 1 rule-based **hit detection** against ShuttleSet's labelled hit frames, as deferred from Phase 1.

## Goals
- **Data:** a stroke dataset from ShuttleSet's 42 available matches. Each stroke gets the hitter's pose sequence and a hitter-centred clip around the labelled hit frame, labelled with the 8 merged classes from `configs/shot_classes.yaml`.
- **Models:** a pose model and a video model trained on the `train` matches and selected on `val` (`configs/splits/shuttleset.json`: 30 / 6 / 6). Results are reported only on the `test` matches.
- **Results:** for both models, macro-F1 (target ≥ 0.70), per-class F1, a confusion matrix and inference speed. Includes a majority-class line for context.
- **Hit detection:** precision, recall and F1 of `detect_hits` on the test matches' rallies at ±5 frames, plus hitter accuracy.
- **Pipeline:** the better shot model becomes the pipeline's `ShotClassifier`.

## Non-goals
- End-to-end shot accuracy from *detected* hits. Shot models are scored on the labelled hit frames, and hit detection is scored separately.
- Improving hit detection itself. It's measured here; improving it is a later step.
- Doubles, tactics, and next-shot prediction.

## Anti-goals
- Any tuning on `test`, and any match in two splits.
- Reporting only accuracy on imbalanced classes. Macro-F1 and per-class F1 are required.
- Using any of the user's mobile data. Downloads and heavy compute run on Kaggle, and only small results come back. Anything over a few hundred MB is asked first.
- Unrecorded provenance. Every Kaggle run is pinned to a commit and records it, as in Phase 2.

## Constraints
- **Kaggle free tier:** T4 x2 accelerator, one GPU run at a time, 12 h per run, 30 GPU-h per week. CPU runs don't use the GPU quota.
- **YouTube downloads work from Kaggle,** checked on 2026-12-11 with two matches at 720p 25 fps.
- **ShuttleSet labels:** a `frame_num` per stroke, at the match's annotation frame rate (25 or 30 fps, derived from `frame_num` against `time`).
  - Also per stroke: the hitter's pixel position (`player_location_x/y`, missing for 3%) and the opponent's.
  - Per match, in `homography.csv`: four court corners.
- **Laptop:** 7 GB of RAM, 4 GB GPU. Only light work runs locally.

## Approaches considered
- **A. A Kaggle chain (chosen).** CPU run: download → GPU run: extract strokes → GPU runs: train each model → GPU run: hit-detection evaluation. Each run reads the previous run's output (`kernel_sources`), so nothing passes through the laptop.
  - **Why:** it uses no user data, gives the most compute, and the outputs chain without uploads.
- **B. Download rally windows on the user's Wi-Fi** (about 2.2 GB) and process locally or upload derived data. Rejected while A works; it's the fallback if YouTube starts blocking Kaggle.
- **C. Fewer matches.** Rejected: rare classes (drive: 1,647 strokes in total) need all the data.

## Design

**1. Videos (Kaggle CPU).**
- `yt-dlp` downloads each available match's video-only 720p mp4.
- **Frame mapping:** a video frame is `round(frame_num / annotation_fps * video_fps)`.
- **Checks per match:** frame rate (annotation vs video) and duration (video vs `match.csv`). Mismatches are flagged in a report, not silently used.
- Failed downloads are retried and then listed.

**2. Strokes (Kaggle GPU).**
- **Window:** for every stroke with a merged class, 32 frames sampled on a fixed time grid of ±0.64 s around the hit, using the nearest video frame. That gives the same seconds at 25 or 30 fps.
- **Pose:** YOLOv8m-pose, the same model the pipeline uses, finds people in each needed frame.
- **Hitter at the hit frame:** the person whose foot point is nearest `player_location`. If that's missing: the person on the side ShuttleSet's `player` (A/B) was on at that stroke, inferred from the nearest stroke with a location; otherwise the stroke is dropped and counted.
- **Through the window:** the hitter is followed frame to frame by nearest foot point.
- **Saved per stroke:** keypoints (32×17×3), boxes (32×4), and 16 hitter-centred crops (every 2nd frame; a square box at 1.5× the person box, 128 px, JPEG). One file per match.
- **Report:** strokes kept, dropped, and why.

**3. Pose model.**
- **Input:** keypoints centred on the hip midpoint and scaled by the box height, plus each keypoint's confidence.
- **Model:** a small transformer encoder (4 layers, d=128), class-weighted cross-entropy, AdamW, seed 42.
- **Augmentation:** horizontal flip, with left/right keypoints swapped.
- **Selection:** best val macro-F1.

**4. Video model.**
- **Model:** torchvision R(2+1)D-18 pretrained on Kinetics-400, a new 8-class head.
- **Input:** 16×112×112 random crops of the 128-px clips (centre crop at eval), class-weighted cross-entropy, AMP, AdamW.
- **Selection:** best val macro-F1.
- The parent design named X3D or VideoMAE as examples. R(2+1)D-18 is in torchvision, so no extra dependency, and it fits a T4.

**5. Scoring (local, from small prediction files).**
- Each training run writes per-stroke predictions for `val` and `test`.
- `scripts/eval_shots.py` computes macro-F1, per-class F1 and confusion matrices into `docs/results/shots.md`, with provenance (commit, weights hash).

**6. Hit detection (Kaggle GPU).**
- **Inputs:** our TrackNet weights, uploaded once as a private Kaggle dataset (about 45 MB; asked first), plus the court corners from `homography.csv`.
- **Per test-match rally:** cut the rally window, run the tracker, players and `detect_hits`, and match hits to labelled frames (greedy, ±5 frames) and hitters.
- **Output:** a small CSV, scored locally.

**7. Pipeline integration.**
- The winning model is wrapped as a `ShotClassifier`.
- **Pose model:** it reads the hitter's keypoints for each hit from the frames table, so no second pose pass.
- **Video model:** it crops around the hitter's boxes from the video.
- **Weights:** downloaded once (about 1–2 MB for the pose model, about 125 MB for the video model; asked first if large).

## Left to the builder
- Exact hyperparameters, epochs within the 12 h limit, the JPEG quality, and how output files are laid out within the choices above.
- How to throttle and retry YouTube downloads.
- Batch sizes that fit a T4.

## As built (added 2026-12-24)
What changed on the way, and why. Results: [`docs/results/shots.md`](../results/shots.md), [`docs/results/hits.md`](../results/hits.md).
- **Approach B, not A.** YouTube began asking Kaggle's addresses to "confirm you're not a bot" on the first full run, so the videos run was retired. Only the labelled rallies are downloaded on the user's own connection (`scripts/download_rally_clips.py`): 3,497 rallies from 42 matches, about 3 GB, each cut from 1 s before its first hit to 1 s after its last. They are uploaded once as a private Kaggle dataset, and the rest of the chain runs on Kaggle as designed.
- **Checks moved to the download.** Each clip's frame rate and frame count are checked against the labels as it is saved; every clip matched its annotation frame rate. One match needed YouTube's HLS stream because its direct stream was refused.
- **Two training matches left out** (`configs/shuttleset_excluded.yaml`): their YouTube video does not line up with the labels. Validation and test are unchanged.
- **Hit-detection evaluation** reads the same rally clips and takes the Phase 2 TrackNet weights straight from that run's output, so nothing extra is uploaded.
- **Inference speed** is measured on the laptop GPU (`scripts/time_shot_classifiers.py`) rather than on Kaggle.
