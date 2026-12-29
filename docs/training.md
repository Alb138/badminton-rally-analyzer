# Training the Models

Two models are trained for the tracking comparison:
- the TrackNet-style heatmap model (`scripts/train_tracknet.py`)
- a YOLOv8 shuttle detector (`scripts/train_yolo.py`)

Both scripts run the same way locally and on Kaggle; only the paths differ.

## Phase 2: shuttle trackers

### 1. Build the training data (local)

```bash
uv run python scripts/build_frame_cache.py --nycu-root data/raw/nycu --out data/cache/nycu_512x288
uv run python scripts/build_yolo_dataset.py --nycu-root data/raw/nycu --splits configs/splits/nycu.json \
    --out data/cache/yolo_nycu --stride 3
```

### 2a. Train on Kaggle (recommended)

Kaggle gives about 30 free GPU hours a week, and runs continue with the browser closed.

**One-time setup:**
1. On kaggle.com, go to **Settings → API → Create New Token** and save the downloaded `kaggle.json` as `~/.kaggle/kaggle.json`.
2. Phone-verify the account (Settings). Kaggle only allows GPU and internet in runs for verified accounts.

The Kaggle CLI runs through uv: `uvx --with six kaggle ...`.

**Upload the raw videos as a private dataset.** It holds the full NYCU videos, which aren't ours to republish, so it must stay private.
- Only the 23 professional (train and val) matches are uploaded, about 1.4 GB.
- The kernels rebuild the frame cache and the YOLO images from the videos on Kaggle (about 30–40 minutes of Kaggle CPU). That's much less to upload than the caches themselves (about 9 GB).
- Use Wi-Fi.

```bash
uv run python scripts/kaggle_prepare.py --username YOUR_KAGGLE_NAME --dataset
uvx --with six kaggle datasets create -p data/kaggle_upload --dir-mode zip      # private by default
```

**Run the training.**
- `kaggle_prepare.py` pins each Kaggle script to the commit you have checked out, so **push that commit to GitHub first**.
- On Kaggle, the script clones this repo and checks out exactly that commit.
- It records the commit in `source_commit.txt` next to the weights. YOLO uses the Ultralytics version from `uv.lock`.

```bash
uvx --with six kaggle kernels push -p outputs/kaggle_push/tracknet --accelerator NvidiaTeslaT4
uvx --with six kaggle kernels push -p outputs/kaggle_push/yolo --accelerator NvidiaTeslaT4
uvx --with six kaggle kernels status YOUR_KAGGLE_NAME/badminton-tracknet-train
```

Add `--smoke` to `kaggle_prepare.py` first to push 1-epoch versions (`badminton-*-train-smoke`). These check the Kaggle environment within minutes before you spend hours of quota.

**Download the weights when the status is `COMPLETE`:**

```bash
uvx --with six kaggle kernels output YOUR_KAGGLE_NAME/badminton-tracknet-train -p outputs/kaggle/tracknet
uvx --with six kaggle kernels output YOUR_KAGGLE_NAME/badminton-yolo-train -p outputs/kaggle/yolo
cp outputs/kaggle/tracknet/tracknet/best.pt models/tracknet_best.pt
cp outputs/kaggle/yolo/yolo/yolov8s/best.pt models/yolo_best.pt
```

Per-epoch metrics are in `tracknet/metrics.csv` and `yolo/yolov8s/results.csv` inside each output.

### 2b. Train locally

The TrackNet-style model fits a 4 GB GPU at batch size 2 to 4 and takes roughly overnight for 30 epochs:

```bash
uv run python scripts/train_tracknet.py --cache-root data/cache/nycu_512x288 \
    --splits-path configs/splits/nycu.json --out-dir outputs/runs/tracknet --batch-size 4 --num-workers 0
cp outputs/runs/tracknet/best.pt models/tracknet_best.pt
```

On Windows, keep `--num-workers 0`. Each data-loading worker is a separate process that loads PyTorch and its CUDA libraries, and on a machine with about 8 GB of RAM that fails with "paging file is too small" (error 1455).

Train YOLOv8 on Kaggle rather than locally:
- At `imgsz=1280` it's very slow on a 4 GB GPU (more than a day for 30 epochs).
- Ultralytics' end-of-epoch validation needs several GB of system RAM early in training, while the model still proposes many weak boxes. On an 8 GB machine it ran out of memory there.

### 3. Evaluate

```bash
uv run python scripts/eval_trackers.py --trackers tracknetv3 tracknet yolo --splits test amateur_test
```

Results go to `docs/results/tracking.md`.

## Phase 3: shot recognition and hit detection

YouTube blocks video downloads from Kaggle ("Sign in to confirm you're not a bot"), so the ShuttleSet
rallies are downloaded on your own connection and uploaded once as a private dataset. Everything else
runs on Kaggle.

### 1. Download the labelled rallies (local, about 3 GB)

```bash
uv run python scripts/download_rally_clips.py --annotations data/raw/shuttleset/set --out data/rally_clips
```

Only the labelled rallies are fetched, from 1 s before the first hit to 1 s after the last, cut
frame-exactly (each clip is re-encoded, so this takes several hours). Rerunning skips finished clips.
`data/rally_clips/rally_manifest.csv` records each clip's start time, which maps ShuttleSet's frame
numbers into the clip.

### 2. Upload them as a private dataset (about 3 GB)

Kaggle unpacks each uploaded folder without its own level, so the match folders go inside one wrapping
folder (a rename, not a copy):

```bash
mkdir data/rally_upload && mv data/rally_clips data/rally_upload/rally_clips
uv run python scripts/kaggle_prepare.py --username YOUR_KAGGLE_NAME --rallies-dataset --kernels strokes
uvx --with six kaggle datasets create -p data/rally_upload --dir-mode zip
```

### 3. Run the Kaggle chain (one GPU run at a time)

`scripts/kaggle_prepare.py --kernels strokes shot_pose shot_video hits` writes each run pinned to the
current commit (push it to GitHub first). Push each with
`kaggle kernels push -p outputs/kaggle_push/<run> --accelerator NvidiaTeslaT4`, smoke versions
(`--smoke`) first:

| Run | Reads | Writes | Time on a T4 |
| --- | --- | --- | --- |
| `strokes` | rally-clip dataset | `<match>.npz/.csv` (hitter poses and crops per stroke), `extract_report.csv` | ~4.5 h |
| `shot_pose` | `strokes` output | `run/`: `best.pt`, `metrics.csv`, `predictions_{val,test}.csv` | ~30 min |
| `shot_video` | `strokes` output | same as `shot_pose` | ~4 h (19 min per epoch) |
| `hits` | rally-clip dataset, Phase 2 `tracknet` output (weights hash checked) | `val/`, `test/`: `hits_eval.csv`, `hits_run.json`, `tables.tar` | ~3.5 h |

`hits` also saves every rally's tracking tables (`tables.tar`), and `hits_train` does the same for the training
matches (~7.5 h, on two GPUs). The hit model learns from those tables, on a laptop in about two minutes:

```bash
uv run python scripts/train_hits.py --train outputs/kaggle/hits_train/train_1 outputs/kaggle/hits_train/train_2 --val outputs/kaggle/hits/val
uv run python scripts/eval_hits.py redetect --input outputs/kaggle/hits/test/hits_eval.csv --tables outputs/kaggle/hits/test/tables --out outputs/hits/hits_eval.csv
```

(Unpack each `tables.tar` into a `tables/` folder beside it first.)

The shot model the pipeline uses learns from the same tables, in about three minutes:

```bash
uv run python scripts/train_shot_paths.py train --train outputs/kaggle/hits_train/train_1 outputs/kaggle/hits_train/train_2 --val outputs/kaggle/hits/val --out src/badminton_analyzer/shotmodels/shot_model.pt
uv run python scripts/train_shot_paths.py score --input outputs/kaggle/hits/test --found outputs/hits/hits_eval.csv --same-strokes-as outputs/kaggle/shot_video/run/predictions_test.csv
```

Both shot training runs leave out the matches in `configs/shuttleset_excluded.yaml` (`train_shots.py --exclude`),
whose YouTube video doesn't line up with the labels.

### 4. Score (local, from the small CSVs)

```bash
uv run python scripts/eval_shots.py --runs paths=outputs/shot_paths video=outputs/kaggle/shot_video/run pose=outputs/kaggle/shot_pose/run
uv run python scripts/eval_hits.py score --input outputs/hits/hits_eval.csv
```

Results go to `docs/results/shots.md` and `docs/results/hits.md`. To use the video or pose model in the pipeline instead,
put its `best.pt` in `models/` (the video one is about 125 MB) and set `shots:` in `configs/pipeline.yaml`:

```bash
cp outputs/kaggle/shot_video/run/best.pt models/shot_video_best.pt
cp outputs/kaggle/shot_pose/run/best.pt models/shot_pose_best.pt
```
