"""Shot classifiers for the pipeline: label each detected hit from the hitter's pose or a clip of the hitter.

Inputs are built the way the training strokes were (strokes/extract.py): 32 samples on a 25 Hz grid
around the hit, the hitter's keypoints normalised by normalize_pose, and for the video model 16 square
crops around the hitter, JPEG-compressed like the stored training clips.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

from badminton_analyzer.data.shuttleset import MERGED_CLASSES
from badminton_analyzer.schema import KPT_LEN
from badminton_analyzer.hitmodel.features import track_from_frames
from badminton_analyzer.shotmodels import path_model
from badminton_analyzer.shotmodels.data import clip_input
from badminton_analyzer.shotmodels.pose_model import PoseTransformer
from badminton_analyzer.shotmodels.video_model import build_video_model
from badminton_analyzer.shots import ShotClassifier, UnknownShotClassifier
from badminton_analyzer.strokes.features import LEFT_HIP, RIGHT_HIP, crop_square, normalize_pose
from badminton_analyzer.strokes.store import JPEG_QUALITY
from badminton_analyzer.strokes.table import CLIP_STRIDE, N_SAMPLES, window_frames
from badminton_analyzer.video_io import iter_frames, read_video_meta

UNKNOWN = "unknown"


def load_shot_model(weights: Path, kind: str) -> tuple[nn.Module, list[str]]:
    path = Path(weights)
    if not path.is_file():
        raise FileNotFoundError(f"shot model weights not found: {path} (train with scripts/train_shots.py, "
                                "see docs/training.md, or set shots.kind: unknown in the config)")
    state = torch.load(path, map_location="cpu", weights_only=True)  # tensors and plain values only
    if state.get("model_kind") != kind:
        raise ValueError(f"{path} holds a {state.get('model_kind')} model, not {kind}")
    classes = list(state.get("classes", MERGED_CLASSES))
    model = PoseTransformer(n_classes=len(classes)) if kind == "pose" else build_video_model(len(classes), False)
    model.load_state_dict(state["model"])
    return model, classes


def hitter_window(frames: pd.DataFrame, hit_frame: int, hitter: str, fps: float):
    """Frame indices, keypoints (32, 17, 3) and boxes (32, 4) of the hitter around the hit; NaN where undetected."""
    idx = np.clip(window_frames(int(hit_frame), fps), 0, len(frames) - 1)
    rows = frames.set_index("frame").reindex(idx)
    found = rows[f"{hitter}_detected"].fillna(False).to_numpy(bool)
    boxes = rows[[f"{hitter}_{c}" for c in ("x1", "y1", "x2", "y2")]].to_numpy(float, copy=True)  # may be a view
    kpts = np.array([np.asarray(k, float).reshape(-1)[:KPT_LEN] if isinstance(k, (list, np.ndarray))
                     else np.full(KPT_LEN, np.nan) for k in rows[f"{hitter}_kpts"]]).reshape(N_SAMPLES, 17, 3)
    boxes[~found], kpts[~found] = np.nan, np.nan
    return idx, kpts, boxes


class _WindowClassifier:
    kind = ""

    def __init__(self, weights: Path | None, device: str | None = None, model: nn.Module | None = None,
                 batch_size: int = 32):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.classes = list(MERGED_CLASSES)
        if model is None:
            model, self.classes = load_shot_model(weights, self.kind)
        self.model = model.to(self.device).eval()
        self.batch_size = batch_size

    @torch.no_grad()
    def _predict(self, inputs: list[np.ndarray]) -> list[str]:
        out = []
        for i in range(0, len(inputs), self.batch_size):
            x = torch.from_numpy(np.stack(inputs[i:i + self.batch_size])).to(self.device)
            out += [self.classes[k] for k in self.model(x).argmax(dim=1).tolist()]
        return out

    def classify(self, video_path: Path, frames: pd.DataFrame, hits: pd.DataFrame) -> list[str]:
        if hits.empty:
            return []
        fps = read_video_meta(Path(video_path)).fps or 30.0
        windows = [hitter_window(frames, f, h, fps) for f, h in zip(hits["hit_frame"], hits["hitter"])]
        usable = [i for i, (_, kp, _) in enumerate(windows)
                  if np.isfinite(kp[:, [LEFT_HIP, RIGHT_HIP], :2]).all(axis=(1, 2)).any()]
        labels = [UNKNOWN] * len(hits)
        if usable:
            for i, label in zip(usable, self._predict(self._inputs(video_path, [windows[i] for i in usable]))):
                labels[i] = label
        return labels


class PoseShotClassifier(_WindowClassifier):
    """Shot type from the hitter's pose sequence (PoseTransformer)."""

    kind = "pose"

    def _inputs(self, video_path, windows):
        return [normalize_pose(kp, bx).reshape(N_SAMPLES, -1).astype(np.float32) for _, kp, bx in windows]


class VideoShotClassifier(_WindowClassifier):
    """Shot type from 16 crops around the hitter (R(2+1)D-18)."""

    kind = "video"

    def _inputs(self, video_path, windows):
        plans = []  # per hit: [(frame index, box)] for the 16 clip samples
        for idx, _, boxes in windows:
            have = [t for t in range(N_SAMPLES) if np.isfinite(boxes[t]).all()]
            plans.append([(int(idx[s]), boxes[min(have, key=lambda t: (abs(s - t), t))])
                          for s in range(0, N_SAMPLES, CLIP_STRIDE)])
        wanted: dict[int, list[tuple[int, int, np.ndarray]]] = {}  # frame -> [(hit, sample, box)]
        for k, plan in enumerate(plans):
            for j, (f, box) in enumerate(plan):
                wanted.setdefault(f, []).append((k, j, box))
        crops: list[list[np.ndarray | None]] = [[None] * len(plan) for plan in plans]
        frame, stop = None, max(wanted)
        for i, frame in enumerate(iter_frames(Path(video_path))):  # crop as frames arrive: keep no whole frames
            for k, j, box in wanted.get(i, []):
                crops[k][j] = _stored_crop(frame, box)
            if i >= stop:
                break
        for f, requests in wanted.items():  # past the end of the video: the last frame read
            for k, j, box in requests:
                if crops[k][j] is None:
                    crops[k][j] = _stored_crop(frame, box)
        return [clip_input(np.stack(c)) for c in crops]


def _stored_crop(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
    """The hitter crop as training saw it: square crop, JPEG round trip at the stored quality, RGB."""
    ok, buf = cv2.imencode(".jpg", crop_square(frame, box), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class PathShotClassifier:
    """Shot type from how the shuttle and both players move around the hit (PathNet). Doesn't read the video again."""

    def __init__(self, weights: Path | str = ""):
        self.model = path_model.load_model(str(weights or path_model.WEIGHTS))

    def classify(self, video_path: Path, frames: pd.DataFrame, hits: pd.DataFrame) -> list[str]:
        if hits.empty:
            return []
        meta = read_video_meta(Path(video_path))
        track = track_from_frames(frames, meta.fps or 30.0, meta.height)
        return path_model.name_shots(self.model, track, [(int(f) // track.step, h) for f, h in zip(hits["hit_frame"], hits["hitter"])])


def make_shot_classifier(cfg: dict) -> ShotClassifier:
    """From the pipeline config's shots section: kind unknown | paths | pose | video, weights, optional device."""
    kind = cfg.get("kind", "unknown")
    if kind == "unknown":
        return UnknownShotClassifier()
    if kind == "paths":
        return PathShotClassifier(cfg.get("weights", ""))
    if kind == "pose":
        return PoseShotClassifier(cfg["weights"], device=cfg.get("device"))
    if kind == "video":
        return VideoShotClassifier(cfg["weights"], device=cfg.get("device"))
    raise ValueError(f"unknown shots.kind {kind!r} (unknown, paths, pose or video)")
