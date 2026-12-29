"""What the hit model sees of a rally, frame by frame.

Everything is in frame heights and measured from the players or as speeds, never as a place in the picture, so
the resolution and where the court sits don't matter. Frames are read at about 30 per second, as in training.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from badminton_analyzer.schema import KPT_LEN, PLAYER_IDS

MODEL_FPS = 30.0
MAX_GAP_S = 0.4  # the path is followed across moments this short without the shuttle
SPEED_STEPS = (1, 2, 4)  # frames
ARMS = slice(5, 11)  # COCO keypoints: shoulders, elbows, wrists (left, right)
WRISTS = slice(4, 6)  # among the arms
N_FEATURES = 2 + 4 * len(SPEED_STEPS) + 2 * (3 + 2 * 6 + 2)


@dataclass(frozen=True)
class Track:
    visible: np.ndarray  # (n,) bool
    shuttle: np.ndarray  # (n, 2)
    boxes: np.ndarray  # (n, 2 players, 4)
    found: np.ndarray  # (n, 2) bool
    arms: np.ndarray  # (n, 2, 6 joints, 2)
    court: np.ndarray  # (n, 2 players, 2) metres on the court; not used to find hits, only to name shots
    fps: float
    step: int = 1  # one row here is this many frames of the clip


def track_from_frames(frames: pd.DataFrame, fps: float, frame_height: int) -> Track:
    step = max(1, round(fps / MODEL_FPS))
    t = frames.iloc[::step]
    n = len(t)
    boxes = np.stack([t[[f"{p}_{c}" for c in ("x1", "y1", "x2", "y2")]].to_numpy(float) for p in PLAYER_IDS], axis=1)
    arms = np.full((n, 2, 6, 2), np.nan)
    for j, p in enumerate(PLAYER_IDS):
        for i, k in enumerate(t[f"{p}_kpts"]):
            if isinstance(k, (list, np.ndarray)):
                arms[i, j] = np.asarray(k, float).reshape(-1)[:KPT_LEN].reshape(17, 3)[ARMS, :2]
    return Track(visible=t["shuttle_visible"].to_numpy(bool),
                 shuttle=(t[["shuttle_x", "shuttle_y"]].to_numpy(float) / frame_height).astype(np.float32),
                 boxes=(boxes / frame_height).astype(np.float32),
                 found=np.stack([t[f"{p}_detected"].to_numpy(bool) for p in PLAYER_IDS], axis=1),
                 arms=(arms / frame_height).astype(np.float32),
                 court=np.stack([t[[f"{p}_court_x", f"{p}_court_y"]].to_numpy(np.float32) for p in PLAYER_IDS], axis=1),
                 fps=fps / step, step=step)


def _bridged(xy: np.ndarray, visible: np.ndarray, max_gap: int) -> np.ndarray:
    """The path with short gaps filled by straight lines; NaN where the shuttle's place is not known."""
    out = np.where(visible[:, None], xy, np.nan)
    seen = np.flatnonzero(visible)
    for a, b in zip(seen[:-1], seen[1:]):
        if 1 < b - a <= max_gap:
            w = np.arange(1, b - a)[:, None] / (b - a)
            out[a + 1:b] = xy[a] * (1 - w) + xy[b] * w
    return out


def _safe(a: np.ndarray, limit: float) -> np.ndarray:
    return np.clip(np.nan_to_num(a), -limit, limit)


def features(t: Track) -> np.ndarray:
    """(N_FEATURES, frames), zero where something was not seen."""
    n = len(t.visible)
    xy = _bridged(t.shuttle, t.visible, max(1, round(MAX_GAP_S * t.fps)))
    out = [t.visible, np.isfinite(xy[:, 0])]
    for k in SPEED_STEPS:
        before, after = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
        if n > k:
            before[k:] = (xy[k:] - xy[:-k]) * t.fps / k
            after[:-k] = before[k:]
        out += [*(_safe(before, 6) / 2).T, *(_safe(after, 6) / 2).T]
    for p in range(len(PLAYER_IDS)):
        x1, y1, x2, y2 = t.boxes[:, p].T
        height = np.maximum(y2 - y1, 0.02)
        head = np.stack([(x1 + x2) / 2, y1], axis=1)
        out += [t.found[:, p], *(_safe((xy - head) / height[:, None], 4) / 2).T]
        out += list(_safe((t.arms[:, p] - head[:, None]) / height[:, None, None], 2).reshape(n, -1).T)
        reach = np.linalg.norm(xy[:, None] - t.arms[:, p, WRISTS], axis=2) / height[:, None]
        out += list(_safe(reach, 4).T / 2)
    return np.stack([np.asarray(a, np.float32) for a in out])
