# Shuttle Tracking Results

Scored with the TrackNetV2/V3 protocol (`src/badminton_analyzer/tracking/evaluate.py`):
tolerance 4 px at 512 px width (10 px at 1280x720); precision = TP/(TP+FP1+FP2), recall = TP/(TP+FN).
`test` is the NYCU dataset's official test set (3 professional matches); `amateur_test` is its 3 amateur matches.
fps is wall-clock frames per second of each tracker's `track()` on this machine, startup included.

<!-- results:start -->
### test

| tracker | precision | recall | F1 | accuracy | TP | FP1 | FP2 | FN | TN | frames | fps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tracknet | 0.958 | 0.918 | 0.937 | 0.900 | 9465 | 155 | 265 | 848 | 1923 | 12656 | 41.0 |
| tracknetv3 | 0.886 | 0.982 | 0.932 | 0.887 | 9815 | 477 | 783 | 176 | 1405 | 12656 | 4.8 |
| yolo | 0.708 | 0.881 | 0.785 | 0.684 | 7290 | 2195 | 816 | 983 | 1372 | 12656 | 34.0 |

Per match (test): F1, with wrong-place detections (FP1) in brackets.

| match | tracknet | tracknetv3 | yolo |
| --- | --- | --- | --- |
| Test/match1 | 0.965 (31) | 0.947 (95) | 0.937 (77) |
| Test/match2 | 0.908 (98) | 0.914 (182) | 0.819 (213) |
| Test/match3 | 0.936 (26) | 0.932 (200) | 0.573 (1905) |

### amateur_test

| tracker | precision | recall | F1 | accuracy | TP | FP1 | FP2 | FN | TN | frames | fps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tracknetv3 | 0.897 | 0.999 | 0.945 | 0.897 | 8481 | 146 | 825 | 8 | 6 | 9466 | 5.9 |
| tracknet | 0.971 | 0.869 | 0.917 | 0.857 | 7471 | 38 | 186 | 1126 | 645 | 9466 | 39.5 |
| yolo | 0.069 | 0.300 | 0.113 | 0.073 | 558 | 6776 | 695 | 1301 | 136 | 9466 | 33.1 |

Per match (amateur_test): F1, with wrong-place detections (FP1) in brackets.

| match | tracknetv3 | tracknet | yolo |
| --- | --- | --- | --- |
| Amateur/match1 | 0.942 (43) | 0.903 (8) | 0.089 (1641) |
| Amateur/match2 | 0.940 (68) | 0.935 (16) | 0.114 (2712) |
| Amateur/match3 | 0.955 (35) | 0.913 (14) | 0.136 (2423) |

Where these scores came from:

- `tracknet` on `amateur_test`: scored 2026-12-11; weights sha256 weights fe5de428
- `tracknet` on `test`: scored 2026-12-11; weights sha256 weights fe5de428
- `tracknetv3` on `amateur_test`: scored 2026-12-10; weights sha256 tracknet_ckpt df867641, inpaintnet_ckpt 5749b66b
- `tracknetv3` on `test`: scored 2026-11-17 (24 rallies) and 2026-12-10 (5 rallies); weights sha256 tracknet_ckpt df867641, inpaintnet_ckpt 5749b66b
- `yolo` on `amateur_test`: scored 2026-12-10; weights sha256 weights f13d146c
- `yolo` on `test`: scored 2026-12-10; weights sha256 weights f13d146c

<!-- results:end -->

## Notes

**Trackers compared**
- `tracknet`: this project's TrackNet-style model (3 frames in, 3 heatmaps out; `tracking/tracknet_model.py`), trained from scratch for 8 epochs on the 20 training matches.
- `yolo`: YOLOv8s fine-tuned as a single-frame shuttle detector at 1280 px for 22 epochs on the same matches. It keeps the most confident box in each frame.
- `tracknetv3`: the public pretrained TrackNetV3 (with its InpaintNet), as a reference point. It was not trained by this project.

All speeds were measured on one RTX 3050 Laptop GPU (4 GB). TrackNetV3 is fed 288-px-tall clips (its internal input size) so it fits in memory; on one rally, that gave the same accuracy as full-resolution input (307 vs 308 of 314 frames).

**Result: the multi-frame model wins**
- On broadcast video, `tracknet` reaches **F1 0.937**. That beats the 0.85 target, edges out the pretrained TrackNetV3 (0.932), and is far ahead of the single-frame YOLO (0.785).
- It's also the fastest: 41 fps end to end, against 34 fps for YOLO and 4.8 fps for TrackNetV3. Its model alone runs at about 65 frames/s.
- It is now the pipeline's default tracker (`configs/pipeline.yaml`).

**Where each tracker goes wrong (test split)**
- **YOLO's main weakness is confident boxes in the wrong place**, with 2,195 such frames (FP1). From a single frame it can't tell the shuttle from other small bright blobs: shoes, line crossings, logos. That's exactly the ambiguity motion across consecutive frames resolves.
- **`tracknet` is the most precise** (0.958), with only 155 wrong-place detections. It's conservative: it misses 848 frames where the shuttle is visible (FN). Most are probably frames where the shuttle is tiny, blurred, or overlapping a player.
- **TrackNetV3 has the highest recall** (0.982), but marks the shuttle "visible" in 783 frames where it isn't (FP2). Its InpaintNet fills gaps in the trajectory, which helps continuity but invents positions when the shuttle is genuinely out of view.

**Amateur footage (a different hall, low camera, several courts)**
- **`tracknet` transfers well, with F1 0.917**, although it never saw amateur footage in training. Its errors are mostly misses (1,126 FN), not false detections (38 FP1).
- **YOLO collapses to F1 0.113**: it puts a confident box on the wrong object in most frames (6,776 FP1). A single-frame detector learns what a broadcast shuttle looks like, and that doesn't carry over to a new venue.
- **TrackNetV3's 0.945 is not a fair comparison.** Its public training data most likely included these same amateur matches.

**Caveats**
- **Small test set:** the official test split has 3 matches (29 rallies, 12,656 frames), so differences of about 0.005 F1 (tracknet vs TrackNetV3) are within noise.
- **Shorter training than planned:** both models trained for fewer epochs than the 30 in the plan (tracknet 8, YOLO 22), to fit Kaggle's free tier (12 h per run, 30 GPU-hours a week). `tracknet`'s validation F1 was still rising at epoch 8 (0.705, 0.882, 0.914, ..., 0.928), so more training would likely help a little.
- **What the speeds include:** each tracker's whole `track()` call, startup included. TrackNetV3 pays for starting a new process and loading its model on every rally.
