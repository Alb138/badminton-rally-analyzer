"""Turn one match video plus its labelled strokes into hitter pose sequences and hitter clips."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from badminton_analyzer.pose import PersonDetection, PoseEstimator
from badminton_analyzer.strokes.features import crop_square
from badminton_analyzer.strokes.hitter import pick_hitter, track_hitter
from badminton_analyzer.strokes.rallies import shift_to_clip
from badminton_analyzer.strokes.store import merge_matches, save_match
from badminton_analyzer.strokes.table import CLIP_STRIDE, N_SAMPLES, video_frame, window_frames
from badminton_analyzer.video_io import iter_frames, read_video_meta

ANCHOR = N_SAMPLES // 2  # the sample at the labelled hit frame


def _detect_all(estimator: PoseEstimator, frames: list[np.ndarray], batch: int) -> list[list[PersonDetection]]:
    if hasattr(estimator, "detect_batch"):
        out = []
        for start in range(0, len(frames), batch):
            out.extend(estimator.detect_batch(frames[start : start + batch]))
        return out
    return [estimator.detect(f) for f in frames]


def _groups(windows: list[np.ndarray]) -> list[list[int]]:
    """Indices of strokes whose windows overlap, merged into groups ordered by start frame."""
    order = sorted(range(len(windows)), key=lambda i: windows[i][0])
    groups: list[list[int]] = []
    end = -1
    for i in order:
        if groups and windows[i][0] <= end:
            groups[-1].append(i)
        else:
            groups.append([i])
        end = max(end, int(windows[i][-1])) if len(groups[-1]) > 1 else int(windows[i][-1])
    return groups


LABEL_SIZE = (1280, 720)  # ShuttleSet's player locations are pixels of a 1280x720 frame


def extract_from_clips(manifest: pd.DataFrame, clips_dir: Path, table: pd.DataFrame, estimator: PoseEstimator,
                       out_dir: Path, batch: int = 16) -> pd.DataFrame:
    """Extract strokes from per-rally clips (rally_manifest.csv) into one stroke file per match.

    Label frames are shifted by each clip's start time; rallies whose clip is missing are counted.
    Returns one report row per match.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for match_id, rallies in manifest.groupby("match_id", sort=True):
        strokes = table[table["match_id"] == match_id]
        parts_dir = out_dir / f"_parts_{match_id}"
        counts = {"kept": 0, "no_location": 0, "no_hitter": 0, "short_video": 0, "no_clip": 0}
        parts, missing = [], 0
        for r in rallies.itertuples(index=False):
            rally = strokes[(strokes["set_id"] == r.set_id) & (strokes["rally"] == r.rally)]
            if r.status != "ok":
                missing += 1
                counts["no_clip"] += len(rally)
                continue
            if rally.empty:
                continue
            part = parts_dir / f"{r.set_id}_{r.rally}"
            for key, n in extract_match(Path(clips_dir) / r.file, shift_to_clip(rally, r.start_s), estimator,
                                        part, batch).items():
                counts[key] += n
            parts.append(part)
        if parts:
            merge_matches(parts, out_dir / match_id)
        else:
            save_match(out_dir / match_id, strokes.iloc[0:0], np.zeros((0, N_SAMPLES, 17, 3)),
                       np.zeros((0, N_SAMPLES, 4)), [])
        shutil.rmtree(parts_dir, ignore_errors=True)
        rows.append({"match_id": match_id, "rallies": len(rallies), "rallies_missing": missing, **counts})
    return pd.DataFrame(rows)


def extract_match(video_path: Path, table: pd.DataFrame, estimator: PoseEstimator, out_path: Path,
                  batch: int = 16) -> dict[str, int]:
    meta = read_video_meta(Path(video_path))
    sx, sy = meta.width / LABEL_SIZE[0], meta.height / LABEL_SIZE[1]  # a download may not be 1280x720
    counts = {"kept": 0, "no_location": 0, "no_hitter": 0, "short_video": 0}
    rows, windows = [], []
    for row in table.itertuples(index=False):
        hit = video_frame(row.frame_num, row.ann_fps, meta.fps)
        if not (np.isfinite(row.player_x) and np.isfinite(row.player_y)):
            counts["no_location"] += 1
        elif hit < 0 or hit >= meta.n_frames:
            counts["short_video"] += 1
        else:
            rows.append(row)
            windows.append(np.clip(window_frames(hit, meta.fps), 0, meta.n_frames - 1))

    kept_rows, keypoints, boxes, clips = [], [], [], []
    groups = _groups(windows)
    frame_iter = enumerate(iter_frames(Path(video_path)))
    for group in groups:
        needed = sorted({int(f) for i in group for f in windows[i]})
        frames: dict[int, np.ndarray] = {}
        for idx, frame in frame_iter:  # one forward pass over the video, shared by all groups
            if idx in needed:
                frames[idx] = frame
            if idx >= needed[-1]:
                break
        if frames:
            available = sorted(frames)
            dets = dict(zip(available, _detect_all(estimator, [frames[i] for i in available], batch)))
        for i in group:
            row, w = rows[i], windows[i]
            if int(w[ANCHOR]) not in frames:  # the video ended before the hit frame
                counts["short_video"] += 1
                continue
            # Samples past the last decoded frame repeat the nearest one that was decoded.
            w = np.array([f if f in frames else max(k for k in frames if k <= f) for f in w])
            per_sample = [dets[int(f)] for f in w]
            anchor = pick_hitter(per_sample[ANCHOR], (row.player_x * sx, row.player_y * sy))
            if anchor is None:
                counts["no_hitter"] += 1
                continue
            path = track_hitter(per_sample, ANCHOR, anchor)
            kp = np.full((N_SAMPLES, 17, 3), np.nan, np.float32)
            bx = np.full((N_SAMPLES, 4), np.nan, np.float32)
            for s, d in enumerate(path):
                if d is not None:
                    kp[s], bx[s] = d.kpts, d.bbox
            clip = []
            for s in range(0, N_SAMPLES, CLIP_STRIDE):
                # Crop around the hitter's box in that frame, or the nearest sample that has one.
                nearest = min((abs(s - t), t) for t, d in enumerate(path) if d is not None)[1]
                clip.append(crop_square(frames[int(w[s])], path[nearest].bbox))
            kept_rows.append(row)
            keypoints.append(kp)
            boxes.append(bx)
            clips.append(clip)
            counts["kept"] += 1
        del frames
    save_match(out_path, pd.DataFrame(kept_rows, columns=table.columns), np.array(keypoints).reshape(-1, N_SAMPLES, 17, 3),
               np.array(boxes).reshape(-1, N_SAMPLES, 4), clips)
    return counts
