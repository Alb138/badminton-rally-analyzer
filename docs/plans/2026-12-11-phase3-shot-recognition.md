# Phase 3: Shot Recognition: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a ShuttleSet stroke dataset on Kaggle (hitter pose sequences and hitter clips around each labelled hit). Train a pose-sequence model and a video-clip model for 8 shot types, and score both on the test matches. Measure Phase 1's hit detection against labelled hit frames. Then plug the better shot model into the pipeline.

**Architecture:**
- The pure logic lives in the package and is unit-tested locally with synthetic data: stroke table, frame mapping, hitter selection, crops, pose normalization, models, metrics.
- Kaggle runs call thin scripts, chained by `kernel_sources`: download (CPU) → extract (GPU) → two training runs (GPU) → hit evaluation (GPU).
- Only small prediction and score files come back to the laptop.

**Tech Stack:** PyTorch 2.11, torchvision (R(2+1)D-18 Kinetics weights), Ultralytics YOLOv8-pose, OpenCV, pandas, yt-dlp, Kaggle CLI; pytest.

**Spec:** `docs/specs/2026-12-11-phase3-shot-recognition-design.md` (parent: `docs/specs/2026-11-15-badminton-analyzer-design.md`)

## Global Constraints

- **Classes:** exactly `MERGED_CLASSES` from `data/shuttleset.py`, in that order (`serve, net, smash, lob, clear, drive, drop, push_rush`). Strokes mapped to `_exclude` are dropped.
- **Splits:** `configs/splits/shuttleset.json` (train 30 / val 6 / test 6 matches). Select on val; report on test only. Training refuses overlapping splits.
- **Window:** 32 samples on a time grid `(k - 16) / 25` s for k = 0..31 (±0.64 s), each taken from the nearest video frame. The clip uses every 2nd sample (16 frames).
- **Frame mapping:** video frame = `round(frame_num / annotation_fps * video_fps)`. The annotation fps is per match, from `frame_num` against `time`, rounded to an integer.
- **Seeds and provenance:** seed 42. Every training run writes `config.json`, `metrics.csv`, `best.pt` and `predictions_{val,test}.csv`. Every Kaggle run is pinned to a commit and writes `source_commit.txt` (Phase 2 pattern).
- **Data use:** no transfer over a few hundred MB through the user's connection without asking. Downloads happen on Kaggle.
- **Attribution:** commits use the user's identity only. No AI credit anywhere.
- **Laptop:** 7 GB RAM, 4 GB GPU. Local work stays light (tests, scoring, small downloads).

## Review Focus

1. **Strokes whose hitter location is missing (3%), or whose nearest detection is a non-player (umpire, line judge).** The hitter is chosen by distance to the labelled location with a cap; otherwise the stroke falls back to the same player's location in the rally, or is dropped and counted. Never silently mislabelled. Test: Task 2.
2. **Matches whose YouTube video differs from the annotated one** (other fps, other length, re-uploaded). They're flagged in the report and excluded from extraction, not silently misaligned. Test: Task 4.
3. **Hit windows near the start or end of a video, or with frames that fail to decode.** Out-of-range samples repeat the nearest valid frame, and a stroke without enough decoded frames is dropped and counted. Test: Task 5.
4. **Crops at the image border.** They're padded, never shifted, so the hitter stays centred. Test: Task 3.
5. **Class imbalance (net 11k vs drive 1.6k).** Class-weighted loss, macro-F1 as the selection metric, and per-class F1 reported. Test: Task 8.

---

### Task 1: Stroke table and frame mapping

**Files:** Create `src/badminton_analyzer/strokes/__init__.py`, `src/badminton_analyzer/strokes/table.py`, `tests/test_strokes_table.py`

**Interfaces:**
- **Consumes:** `load_shuttleset_strokes`, `load_shot_class_map`, `apply_class_map`, `MERGED_CLASSES` (`data/shuttleset.py`).
- **Produces:**
  - `N_SAMPLES = 32`, `SAMPLE_STEP_S = 1 / 25`, `CLIP_STRIDE = 2`
  - `annotation_fps(strokes: pd.DataFrame) -> int`: one match's `(max frame_num − min frame_num) / (max time − min time)`, rounded. `time` is `H:MM:SS`.
  - `build_stroke_table(strokes: pd.DataFrame, class_map: dict[str, str]) -> pd.DataFrame`:
    - columns `stroke_id, match_id, set_id, rally, ball_round, frame_num, ann_fps, shot_class, label, player, player_x, player_y`
    - `label` is the index in `MERGED_CLASSES`
    - `stroke_id = f"{match_id}|{set_id}|{rally}|{ball_round}"`
    - a missing `player_x/y` is filled from the same player's nearest stroke (by `ball_round`) in the same rally; still missing → NaN
  - `video_frame(frame_num: float, ann_fps: float, video_fps: float) -> int`
  - `window_frames(hit_frame: int, video_fps: float) -> np.ndarray`: 32 ints, the nearest frame to `hit_frame + (k-16)/25*video_fps`

- [ ] **Step 1: Write the failing tests**

```python
def strokes(rows):  # rows: (set, rally, round, frame, time, player, type, x, y)
    return pd.DataFrame(rows, columns=["set_id", "rally", "ball_round", "frame_num", "time", "player", "type",
                                       "player_location_x", "player_location_y"]).assign(match_id="M")

def test_annotation_fps_from_frames_and_time():
    s = strokes([("set1", 1, 1, 100, "0:00:04", "A", "smash", 1, 1), ("set1", 1, 2, 1600, "0:01:04", "B", "lob", 1, 1)])
    assert annotation_fps(s) == 25

def test_stroke_table_maps_classes_and_drops_excluded():
    s = strokes([("set1", 1, 1, 100, "0:00:04", "A", "s", 10, 20), ("set1", 1, 2, 130, "0:00:05", "B", "u", 30, 40),
                 ("set1", 1, 3, 1600, "0:01:04", "A", "l", 50, 60)])
    t = build_stroke_table(s, {"s": "smash", "u": "_exclude", "l": "lob"})
    assert t["shot_class"].tolist() == ["smash", "lob"]
    assert t["label"].tolist() == [MERGED_CLASSES.index("smash"), MERGED_CLASSES.index("lob")]
    assert t["stroke_id"].iloc[0] == "M|set1|1|1" and (t["ann_fps"] == 25).all()

def test_missing_location_filled_from_same_player_in_rally():
    s = strokes([("set1", 1, 1, 100, "0:00:04", "A", "s", 10, 20), ("set1", 1, 2, 130, "0:00:05", "B", "s", 30, 40),
                 ("set1", 1, 3, 160, "0:00:06", "A", "s", np.nan, np.nan), ("set1", 2, 1, 1600, "0:01:04", "A", "s", np.nan, np.nan)])
    t = build_stroke_table(s, {"s": "smash"}).set_index("ball_round", append=True)
    assert t.iloc[2][["player_x", "player_y"]].tolist() == [10, 20]   # A's location from round 1
    assert np.isnan(t.iloc[3]["player_x"])                             # other rally: no A location -> NaN

def test_frame_mapping_and_window():
    assert video_frame(250, 25, 50) == 500 and video_frame(300, 30, 25) == 250
    w = window_frames(1000, 25.0)
    assert len(w) == 32 and w[16] == 1000 and w[0] == 984 and w[-1] == 1015
    assert window_frames(1000, 30.0)[0] == 981   # -0.64 s at 30 fps
```

- [ ] **Step 2: Run the tests.** Expected: FAIL. Run: `uv run pytest tests/test_strokes_table.py -v`
- [ ] **Step 3: Implement `strokes/table.py`.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Run on the real annotations.**

  Run: `uv run python -c "...build_stroke_table on data/raw/shuttleset/set..."`

  Expected: about 33.5k strokes across 42 available matches, every `ann_fps` in {25, 30}, under 3% of `player_x` missing after filling. Paste the counts into the commit message.
- [ ] **Step 6: Commit** with `git commit -m "feat: ShuttleSet stroke table with frame mapping and time-grid windows"`

---

### Task 2: Hitter selection and tracking

**Files:** Create `src/badminton_analyzer/strokes/hitter.py`, `tests/test_strokes_hitter.py`

**Interfaces:**
- **Consumes:** `PersonDetection`, `foot_point` (`pose.py`).
- **Produces:**
  - `MAX_PICK_PX = 150.0`, `MAX_STEP_PX = 80.0`
  - `pick_hitter(dets: list[PersonDetection], target_xy: tuple[float, float], max_px=MAX_PICK_PX) -> PersonDetection | None`: the detection whose foot point is nearest `target_xy`, if within `max_px`.
  - `track_hitter(dets_per_frame: list[list[PersonDetection]], anchor_index: int, anchor: PersonDetection, max_step_px=MAX_STEP_PX) -> list[PersonDetection | None]`:
    - follows the anchor forwards and backwards from `anchor_index` by nearest foot point
    - a frame with no detection within `max_step_px` gets `None` and doesn't move the reference point

- [ ] **Step 1: Write the failing tests** (`det(foot, conf)` helper as in `tests/test_pose.py`)

```python
def test_pick_hitter_takes_nearest_to_labelled_location():
    near, umpire = det((640, 600), .9), det((100, 400), .95)
    assert pick_hitter([umpire, near], (650, 590)) is near

def test_pick_hitter_refuses_far_detections():
    assert pick_hitter([det((100, 400), .9)], (650, 590)) is None

def test_track_follows_the_hitter_not_the_opponent():
    frames = [[det((600 + 5 * i, 600), .9), det((640, 260), .9)] for i in range(5)]
    path = track_hitter(frames, 2, frames[2][0])
    assert [round(foot_point(d)[0]) for d in path] == [600, 605, 610, 615, 620]

def test_track_leaves_gap_when_hitter_missing():
    frames = [[det((600, 600), .9)], [], [det((605, 600), .9)]]
    path = track_hitter(frames, 0, frames[0][0])
    assert path[1] is None and path[2] is frames[2][0]
```

- [ ] **Step 2: Run the tests.** Expected: FAIL. Run: `uv run pytest tests/test_strokes_hitter.py -v`
- [ ] **Step 3: Implement `strokes/hitter.py`.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with `git commit -m "feat: hitter selection by labelled location and frame-to-frame tracking"`

---

### Task 3: Crops and pose features

**Files:** Create `src/badminton_analyzer/strokes/features.py`, `tests/test_strokes_features.py`

**Interfaces:**
- **Produces:**
  - `CROP_SCALE = 1.5`, `CROP_PX = 128`
  - `crop_square(frame: np.ndarray, bbox: np.ndarray, scale=CROP_SCALE, out_px=CROP_PX) -> np.ndarray`:
    - a square of side `scale * max(w, h)` centred on the box centre, resized to `out_px`
    - areas outside the frame are zero-padded (the crop is never shifted)
  - `normalize_pose(kpts: np.ndarray, boxes: np.ndarray) -> np.ndarray`:
    - input (T,17,3) and (T,4); NaN rows for frames without a hitter
    - output (T,17,3) float32: x and y relative to the hip midpoint (COCO 11, 12) divided by the box height; confidence kept
    - frames without a hitter → zeros
  - `FLIP_PAIRS = [(1,2),(3,4),(5,6),(7,8),(9,10),(11,12),(13,14),(15,16)]`
  - `flip_pose(features: np.ndarray) -> np.ndarray`: negates x and swaps each left/right pair.

- [ ] **Step 1: Write the failing tests**

```python
def test_crop_is_centred_and_square():
    frame = np.zeros((720, 1280, 3), np.uint8); frame[300:340, 600:640] = 255
    out = crop_square(frame, np.array([600, 300, 640, 340.]), scale=1.5, out_px=64)
    assert out.shape == (64, 64, 3) and out[32, 32].all() and not out[0, 0].any()

def test_crop_at_border_is_padded_not_shifted():
    frame = np.full((100, 100, 3), 200, np.uint8)
    out = crop_square(frame, np.array([0, 0, 20, 20.]), scale=2.0, out_px=40)
    assert not out[0, 0].any() and out[39, 39].all()   # top-left outside the frame -> zeros

def test_normalize_pose_centres_on_hips_and_scales_by_height():
    k = np.zeros((1, 17, 3)); k[0, :, 2] = 1; k[0, 11, :2] = (90, 200); k[0, 12, :2] = (110, 200); k[0, 0, :2] = (100, 100)
    f = normalize_pose(k, np.array([[50, 50, 150, 250.]]))
    assert f[0, 0, :2].tolist() == [0.0, -0.5] and f[0, 0, 2] == 1.0

def test_missing_frames_become_zeros():
    k = np.full((2, 17, 3), np.nan); b = np.full((2, 4), np.nan)
    assert not normalize_pose(k, b).any()

def test_flip_swaps_left_right_and_mirrors_x():
    f = np.zeros((1, 17, 3), np.float32); f[0, 5, 0] = 0.3; f[0, 6, 0] = -0.2
    g = flip_pose(f)
    assert g[0, 5, 0] == pytest.approx(0.2) and g[0, 6, 0] == pytest.approx(-0.3)
```

- [ ] **Step 2: Run the tests.** Expected: FAIL. Run: `uv run pytest tests/test_strokes_features.py -v`
- [ ] **Step 3: Implement `strokes/features.py`.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with `git commit -m "feat: hitter crops and normalized, flippable pose features"`

---

### Task 4: Video download and checks (Kaggle CPU run)

**Files:** Create `src/badminton_analyzer/strokes/videos.py`, `scripts/download_shuttleset_videos.py`, `tests/test_strokes_videos.py`

**Interfaces:**
- **Produces:**
  - `check_video(video_fps: float, video_minutes: float, ann_fps: int, expected_minutes: float) -> list[str]`:
    - issues (empty means OK)
    - flags an fps mismatch beyond ±0.5
    - flags a length mismatch beyond ±2 min; `match.csv`'s `duration` is in minutes and counts only play, so the video may be **longer**, never shorter by more than 2 min
  - `download_matches(items: list[tuple[str, str]], out_dir: Path, downloader: Callable[[str, Path], None], retries: int = 3, pause_s: float = 20) -> dict[str, str]`:
    - maps match id to `"ok"` or an error message
    - skips files that already exist
- **Script:** `download_shuttleset_videos.py --match-csv ... --splits configs/splits/shuttleset.json --out /kaggle/working/videos --report /kaggle/working/videos_report.csv`
  - Downloads with `yt-dlp -f "bv*[height<=720][ext=mp4]"`.
  - Probes with `ffprobe`.
  - Writes a report CSV with columns `match_id, status, video_fps, video_minutes, ann_fps, issues`.

- [ ] **Step 1: Write the failing tests**

```python
def test_check_video_accepts_matching_and_longer_videos():
    assert check_video(25.0, 90.0, 25, 83) == []

def test_check_video_flags_fps_and_short_videos():
    issues = check_video(50.0, 70.0, 25, 83)
    assert any("fps" in i for i in issues) and any("shorter" in i for i in issues)

def test_download_retries_then_reports(tmp_path):
    calls = {"a": 0}
    def flaky(url, out):
        calls["a"] += 1
        if calls["a"] < 2: raise RuntimeError("HTTP 429")
        out.write_bytes(b"x")
    status = download_matches([("m1", "u1")], tmp_path, flaky, retries=3, pause_s=0)
    assert status == {"m1": "ok"} and calls["a"] == 2

def test_download_skips_existing_files(tmp_path):
    (tmp_path / "m1.mp4").write_bytes(b"x")
    def boom(url, out): raise AssertionError("should not download")
    assert download_matches([("m1", "u1")], tmp_path, boom, pause_s=0) == {"m1": "ok"}
```

- [ ] **Step 2: Run the tests.** Expected: FAIL. Run: `uv run pytest tests/test_strokes_videos.py -v`
- [ ] **Step 3: Implement `strokes/videos.py` and the script.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with `git commit -m "feat: ShuttleSet video download with retries and fps/length checks"`

---

### Task 5: Stroke extraction and storage

**Files:** Create `src/badminton_analyzer/strokes/store.py`, `src/badminton_analyzer/strokes/extract.py`, `scripts/extract_strokes.py`, `tests/test_strokes_extract.py`

**Interfaces:**
- **Consumes:** Tasks 1–3; `PoseEstimator`, `YoloPoseEstimator` (`pose.py`).
- **Produces, `store.py`:**
  - `save_match(path: Path, table: pd.DataFrame, keypoints: np.ndarray, boxes: np.ndarray, clips: list[list[np.ndarray]], quality: int = 90) -> None`:
    - writes `path.with_suffix(".npz")` with `keypoints` (N,32,17,3) float16, `boxes` (N,32,4) float16, `jpeg` uint8 1-D, and `offsets` int64 of length N*16+1 (no pickle)
    - writes `path.with_suffix(".csv")` with the table rows
  - `load_match(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, Callable[[int], np.ndarray]]`: the last item decodes stroke i's clip to (16,128,128,3) RGB uint8.
- **Produces, `extract.py`:** `extract_match(video_path: Path, table: pd.DataFrame, estimator: PoseEstimator, out_path: Path, batch: int = 16) -> dict[str, int]`:
  - Decodes only the frames needed by the match's windows, in order, in one pass.
  - Picks the hitter at sample 16 (`pick_hitter` on `player_x/y`) and tracks it with `track_hitter`.
  - Saves kept strokes and returns counts `{"kept", "no_location", "no_hitter", "short_video"}`.
  - **Short video:** a window running past the end of the video repeats the nearest decoded frame. A hit frame beyond the end counts as `short_video`.
- **Script:** `extract_strokes.py --videos DIR --report videos_report.csv --annotations DIR --class-map configs/shot_classes.yaml --out DIR [--matches ...]`
  - Skips matches whose report has issues or status ≠ ok.
  - Writes `extract_report.csv`.

- [ ] **Step 1: Write the failing tests** (synthetic: `make_video` 60 frames at 25 fps, 1280×720; a fake estimator returns a near player at foot (640, 600) and an umpire at (100, 400) on every frame)

```python
def test_extract_keeps_strokes_with_hitter_and_counts_drops(tmp_path):
    table = stroke_rows([(30, 640, 600), (40, np.nan, np.nan), (100, 640, 600)])  # frame, x, y (25 fps)
    counts = extract_match(video, table, FakeTwoPeople(), tmp_path / "M")
    assert counts == {"kept": 1, "no_location": 1, "no_hitter": 0, "short_video": 1}
    t, kp, boxes, clip = load_match(tmp_path / "M")
    assert len(t) == 1 and kp.shape == (1, 32, 17, 3) and boxes.shape == (1, 32, 4)
    assert clip(0).shape == (16, 128, 128, 3)

def test_window_past_the_end_repeats_last_frame(tmp_path):
    table = stroke_rows([(58, 640, 600)])          # window runs past frame 59
    assert extract_match(video, table, FakeTwoPeople(), tmp_path / "M")["kept"] == 1

def test_store_roundtrip_without_pickle(tmp_path):
    ...  # save_match then np.load(..., allow_pickle=False) succeeds and load_match returns identical arrays
```

- [ ] **Step 2: Run the tests.** Expected: FAIL. Run: `uv run pytest tests/test_strokes_extract.py -v`
- [ ] **Step 3: Implement `store.py`, `extract.py` and the script.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Local real check.**
  - Run `extract_match` on the Fuzhou rally clip already in `data/clips/` (25 fps, starts at 9:14).
  - Use the strokes of set 1 rally 5, shifted by `-9*60*25 - 14*25`, with the real `YoloPoseEstimator`.
  - Expected: 16 kept. The hitter crops at the hit frame show the labelled player (check one by eye).
- [ ] **Step 6: Commit** with `git commit -m "feat: stroke extraction into per-match pose and clip files"`

---

### Task 6: Kaggle runs: download and extraction

**Files:** Create `kaggle/videos/videos_kernel.py`, `kaggle/strokes/strokes_kernel.py`; modify `scripts/kaggle_prepare.py` (new kernels, `kernel_sources`, GPU on/off per kernel); test in `tests/test_kaggle_prepare.py`

**Interfaces:**
- **`kaggle_prepare.py`:**
  - Writes `badminton-shuttleset-videos` (CPU, internet) and `badminton-shuttleset-strokes` (GPU T4 x2; `kernel_sources` = the videos kernel).
  - Both are pinned to `REF` like the Phase 2 kernels.
- **Videos kernel:** clones the repo at `REF`, installs `yt-dlp`, then runs `download_shuttleset_videos.py` for all available matches into `/kaggle/working/videos`.
- **Strokes kernel:**
  - Finds `videos_report.csv` and `videos/` under `/kaggle/input/**`.
  - Installs `ultralytics==8.4.213` and runs `extract_strokes.py` into `/kaggle/working/strokes`.
  - Writes `source_commit.txt`.

- [ ] **Step 1: Extend the test**

```python
def test_phase3_kernels_chain_and_pin(tmp_path):
    ...  # run kaggle_prepare.py; strokes metadata has kernel_sources ["someone/badminton-shuttleset-videos"],
         # enable_gpu True; videos metadata enable_gpu False, enable_internet True; both kernels contain REF = HEAD
```

- [ ] **Step 2: Run it.** Expected: FAIL. Run: `uv run pytest tests/test_kaggle_prepare.py -v`
- [ ] **Step 3: Implement the kernels and `kaggle_prepare.py` changes.**
- [ ] **Step 4: Run the tests.** Expected: PASS. Then commit, and push the branch (Kaggle checks out the pinned commit).
- [ ] **Step 5: Run the videos kernel.** Expected: `videos_report.csv` has 42 rows, most `ok` with no issues. Download only the report (small). Matches with issues are listed in the ledger.
- [ ] **Step 6: Run the strokes kernel.** Expected: `extract_report.csv` keeps most strokes (target over 90% of eligible strokes). Download only the reports and one small match file for a local look at a few crops.
- [ ] **Step 7: Commit** the reports under `docs/results/` with `git commit -m "docs: ShuttleSet video and stroke extraction reports"`

---

### Task 7: Shot datasets and the pose model

**Files:** Create `src/badminton_analyzer/shotmodels/__init__.py`, `shotmodels/data.py`, `shotmodels/pose_model.py`, `tests/test_shotmodels.py`

**Interfaces:**
- **Consumes:** `load_match` (Task 5); `normalize_pose`, `flip_pose` (Task 3); `MERGED_CLASSES`.
- **Produces:**
  - `load_split(data_dir: Path, match_ids: list[str]) -> list[tuple[Path, int]]`: (match file, stroke index) items.
  - `class PoseStrokes(Dataset)`: `(features float32 (32, 51), label int, stroke_id str)`. With `augment=True`, flips with p = 0.5 (seeded by `seed + index + epoch * 100003`; `set_epoch(e)`).
  - `class ClipStrokes(Dataset)`:
    - returns `(clip float32 (3, 16, 112, 112) normalised with Kinetics mean/std, label, stroke_id)`
    - `augment=True`: random 112 crop + horizontal flip
    - otherwise a centre crop
  - `class PoseTransformer(nn.Module)`: `__init__(n_classes=8, d=128, layers=4, heads=4, t=32)`; `(B, 32, 51) -> (B, n_classes)` logits. Linear embedding + learned positions + TransformerEncoder + mean pool.
  - `class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor`: inverse frequency, normalised to mean 1.

- [ ] **Step 1: Write the failing tests** (synthetic match file written with `save_match`)

```python
def test_pose_dataset_shapes_and_flip_is_seeded(tmp_path):
    ds = PoseStrokes(items, augment=True, seed=1)
    x, y, sid = ds[0]
    assert x.shape == (32, 51) and isinstance(y, int) and sid.startswith("M|")
    ds.set_epoch(0); a = ds[0][0]; ds.set_epoch(0); b = ds[0][0]
    assert np.array_equal(a, b)

def test_clip_dataset_normalised_shape(tmp_path):
    x, y, _ = ClipStrokes(items)[0]
    assert x.shape == (3, 16, 112, 112) and x.dtype == np.float32

def test_pose_transformer_logits():
    assert PoseTransformer()(torch.zeros(2, 32, 51)).shape == (2, 8)

def test_class_weights_favour_rare_classes():
    w = class_weights(np.array([0, 0, 0, 1]), 2)
    assert w[1] > w[0] and torch.isclose(w.mean(), torch.tensor(1.0))
```

- [ ] **Step 2: Run the tests.** Expected: FAIL. Run: `uv run pytest tests/test_shotmodels.py -v`
- [ ] **Step 3: Implement `data.py` and `pose_model.py`.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with `git commit -m "feat: shot datasets and pose-sequence transformer"`

---

### Task 8: Training harness, video model and metrics

**Files:** Create `shotmodels/video_model.py`, `shotmodels/train.py`, `shotmodels/metrics.py`, `scripts/train_shots.py`, `tests/test_shot_train.py`

**Interfaces:**
- **Produces:**
  - `build_video_model(n_classes=8, pretrained=True) -> nn.Module`: torchvision `r2plus1d_18` with weights `R2Plus1D_18_Weights.KINETICS400_V1` when pretrained, `fc` replaced.
  - `macro_f1(y_true, y_pred, n_classes) -> float`; `per_class_f1(...) -> list[float]`; `confusion(...) -> np.ndarray` (n×n, rows = true).
  - `@dataclass ShotTrainConfig(data_dir: Path, splits_path: Path, out_dir: Path, model: str, epochs: int = 30, batch_size: int = 64, lr: float = 1e-3, weight_decay: float = 0.05, num_workers: int = 2, seed: int = 42, amp: bool = True, device: str | None = None, pretrained: bool = True, max_items: int | None = None)`. `model` is `"pose"` or `"video"`.
  - `train_shots(cfg) -> Path`:
    - refuses overlapping splits (`check_disjoint` from `train_tracknet.py`)
    - class-weighted CE; AdamW with cosine schedule
    - selects best val macro-F1 → `best.pt`
    - writes `config.json`, `metrics.csv` (`epoch, train_loss, val_macro_f1, val_accuracy, seconds`) and `predictions_val.csv` / `predictions_test.csv` (`stroke_id, match_id, label, pred, p_0..p_7`) from the best checkpoint
- **CLI:** `scripts/train_shots.py` exposes every field.

- [ ] **Step 1: Write the failing tests**

```python
def test_macro_f1_averages_classes_equally():
    assert macro_f1(np.array([0, 0, 0, 1]), np.array([0, 0, 0, 0]), 2) == pytest.approx((6/7 + 0) / 2)

def test_confusion_rows_are_true_labels():
    assert confusion(np.array([0, 1, 1]), np.array([0, 0, 1]), 2).tolist() == [[1, 0], [1, 1]]

def test_pose_training_writes_predictions(tmp_path):   # synthetic 3 matches, CPU, 1 epoch
    best = train_shots(ShotTrainConfig(data, splits, tmp_path / "run", model="pose", epochs=1, batch_size=4,
                                       num_workers=0, amp=False, device="cpu"))
    p = pd.read_csv(tmp_path / "run" / "predictions_test.csv")
    assert best.exists() and set(p.columns) >= {"stroke_id", "label", "pred", "p_0", "p_7"}
    assert len(pd.read_csv(tmp_path / "run" / "metrics.csv")) == 1

def test_video_model_runs_untrained_on_cpu():
    m = build_video_model(pretrained=False).eval()
    assert m(torch.zeros(1, 3, 16, 112, 112)).shape == (1, 8)

def test_overlapping_splits_refused(tmp_path):
    with pytest.raises(ValueError, match="M1"):
        train_shots(ShotTrainConfig(data, leaky_splits, tmp_path / "r", model="pose", epochs=1, num_workers=0, device="cpu"))
```

- [ ] **Step 2: Run the tests.** Expected: FAIL. Run: `uv run pytest tests/test_shot_train.py -v`
- [ ] **Step 3: Implement `video_model.py`, `metrics.py`, `train.py` and the CLI.**
- [ ] **Step 4: Run the full suite.** Expected: all PASS.
- [ ] **Step 5: Commit** with `git commit -m "feat: shot training harness, R(2+1)D video model and macro-F1 metrics"`

---

### Task 9: Kaggle training runs and scoring

**Files:** Create `kaggle/shot_pose/shot_pose_kernel.py`, `kaggle/shot_video/shot_video_kernel.py`, `scripts/eval_shots.py`; modify `scripts/kaggle_prepare.py`, `tests/test_kaggle_prepare.py`

**Interfaces:**
- **Training kernels:** read strokes via `kernel_sources` = `badminton-shuttleset-strokes`, run `train_shots.py`, and save the run folder and `source_commit.txt`.
  - Pose: 60 epochs, batch 256, lr 1e-3.
  - Video: 12 epochs, batch 32, lr 1e-4. Epochs are sized to stay under 10 h from a 1-epoch timing in the smoke run.
- **`eval_shots.py --runs pose=DIR video=DIR --out docs/results/shots.md`:**
  - Per model on `test`: macro-F1, accuracy, per-class F1, confusion matrix.
  - A majority-class line; the val macro-F1 next to it; provenance (commit, weights sha256).
  - Text between results markers (reusing `tracking/report.py`'s `write_results`).

- [ ] **Step 1:** Extend the kaggle_prepare test with the two training kernels (GPU, `kernel_sources`), then run it (FAIL), implement, run again (PASS).
- [ ] **Step 2:** Write `eval_shots.py` with a test on synthetic prediction files: majority line, macro-F1 and a confusion table appear.
- [ ] **Step 3:** Commit and push. Run each training kernel as a smoke version first (`--max-items 2000 --epochs 1`), then the full runs. Download only the run folders' CSVs and JSONs (small). The pose `best.pt` (~2 MB) is fine; the video `best.pt` (~125 MB) is asked first.
- [ ] **Step 4:** `uv run python scripts/eval_shots.py --runs pose=outputs/kaggle/shot_pose/run video=outputs/kaggle/shot_video/run`. Expected: `docs/results/shots.md` with both models' test macro-F1.
- [ ] **Step 5: Commit** with `git commit -m "docs: shot recognition results (pose vs video)"`

---

### Task 10: Hit-detection evaluation

**Files:** Create `src/badminton_analyzer/hit_eval.py`, `scripts/eval_hits.py`, `kaggle/hits/hits_kernel.py`, `tests/test_hit_eval.py`; modify `src/badminton_analyzer/pipeline.py` (extract `build_frames_table`)

**Interfaces:**
- **`pipeline.build_frames_table(video_path, calibration, tracker, pose, cfg) -> pd.DataFrame`:** the tracker-then-pose part of `run_pipeline`, which `run_pipeline` now calls. Existing pipeline tests must still pass.
- **`match_hits(pred: list[int], true: list[int], tolerance: int) -> tuple[int, int, int, list[tuple[int, int]]]`:** greedy one-to-one by smallest distance, returning `(tp, fp, fn, pairs)`.
- **`hitter_side(court_y: float) -> str`:** `"near"` if `court_y > NET_Y_M`, else `"far"`.
- **`eval_hits.py`** (Kaggle GPU; reads videos via `kernel_sources` and the TrackNet weights from a private dataset):
  - Per test-match rally: cut `[first hit − 1 s, last hit + 1 s]` with ffmpeg, and calibrate from `homography.csv` corners.
  - Run `build_frames_table` and `detect_hits`.
  - Write `hits_eval.csv`: `match_id, rally, true_frames, pred_frames, pred_hitters, true_sides`.
  - Score locally into `docs/results/hits.md`: precision, recall and F1 at ±5 frames, plus hitter accuracy on matched pairs.

- [ ] **Step 1: Write the failing tests**

```python
def test_match_hits_is_one_to_one_within_tolerance():
    tp, fp, fn, pairs = match_hits([10, 12, 50], [11, 40], tolerance=5)
    assert (tp, fp, fn) == (1, 2, 1) and pairs == [(10, 11)]

def test_hitter_side_from_court_y():
    assert hitter_side(9.0) == "near" and hitter_side(3.0) == "far"

def test_build_frames_table_matches_run_pipeline(tmp_path):   # fakes from tests/helpers.py
    ...  # build_frames_table(...) equals the frames.parquet run_pipeline writes for the same inputs
```

- [ ] **Step 2: Run the tests.** Expected: FAIL. Run: `uv run pytest tests/test_hit_eval.py -v`
- [ ] **Step 3: Implement.** Refactor `run_pipeline` to call `build_frames_table`, then run the full suite (PASS).
- [ ] **Step 4: Run the hit evaluation on Kaggle.**
  - Ask the user before uploading `models/tracknet_best.pt` (45 MB) as a private dataset.
  - Run the hits kernel, download `hits_eval.csv` and score it.
- [ ] **Step 5: Commit** with `git commit -m "feat: hit-detection evaluation against ShuttleSet hit frames"`

---

### Task 11: Shot classifier in the pipeline

**Files:** Create `src/badminton_analyzer/shotmodels/classifier.py`, `tests/test_shot_classifier.py`; modify `pipeline.build_default_components`, `configs/pipeline.yaml`, `README.md`

**Interfaces:**
- **`PoseShotClassifier(weights: Path, device=None)`:** implements `ShotClassifier.classify(video_path, frames, hits) -> list[str]`.
  - For each hit, gathers the hitter's keypoints and boxes from `frames` at `window_frames(hit_frame, fps)`, clamped to the table.
  - Applies `normalize_pose`, then predicts.
  - Returns class names, or `"unknown"` when the hitter has no keypoints in the window.
- **`VideoShotClassifier(weights: Path, device=None)`:** the same, but crops the hitter's boxes from the decoded video.
- **Config:** `pipeline.yaml` gains a `shots:` section with `kind: pose | video | unknown` and `weights:`. `build_default_components` builds it; a missing weights file gives a clear error.
- **Wiring:** whichever model won Task 9 becomes the default.

- [ ] **Step 1: Write the failing tests** (tiny model with fixed logits, injected; frames from `build_frames`)

```python
def test_pose_classifier_labels_each_hit(tmp_path):
    labels = PoseShotClassifier(None, model=FixedLogits(MERGED_CLASSES.index("smash"))).classify(video, frames, hits)
    assert labels == ["smash"] * len(hits)

def test_classifier_says_unknown_without_hitter_keypoints():
    ...  # frames where the hitter was never detected -> "unknown"

def test_pipeline_builds_shot_classifier_from_config(tmp_path):
    ...  # kind: pose with an existing tiny checkpoint -> PoseShotClassifier; missing weights -> FileNotFoundError naming the path
```

- [ ] **Step 2: Run the tests.** Expected: FAIL. Run: `uv run pytest tests/test_shot_classifier.py -v`
- [ ] **Step 3: Implement**, then download the winner's weights (asking first if over a few hundred MB) into `models/`.
- [ ] **Step 4: Rerun the pipeline** on `Test/match1/1_05_03` and the Fuzhou clip. Expected: real shot labels in `stats.json` and in the video; check two frames by eye.
- [ ] **Step 5: Update the README** (status Phase 3, results table), run the full suite, commit with `git commit -m "feat: shot recognition in the pipeline; Phase 3 results"`
