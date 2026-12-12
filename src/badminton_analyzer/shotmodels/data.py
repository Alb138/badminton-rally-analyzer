"""Datasets over the per-match stroke files written by strokes/extract.py."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from badminton_analyzer.strokes.features import flip_pose, normalize_pose
from badminton_analyzer.strokes.store import CLIP_FRAMES

CLIP_PX = 112
KINETICS_MEAN = np.array([0.43216, 0.394666, 0.37645], np.float32)  # torchvision R(2+1)D-18 preprocessing
KINETICS_STD = np.array([0.22803, 0.22145, 0.216989], np.float32)
EPOCH_STRIDE = 100003  # keeps (index, epoch) seeds from colliding


def load_split(data_dir: Path, match_ids: list[str]) -> list[tuple[Path, int]]:
    """(match file without suffix, stroke index) for every stroke of the given matches."""
    items = []
    for match in match_ids:
        path = Path(data_dir) / match
        if not path.with_suffix(".csv").exists():
            raise FileNotFoundError(f"no stroke file for match {match} in {data_dir}")
        n = len(pd.read_csv(path.with_suffix(".csv"), usecols=["stroke_id"]))
        items += [(path, i) for i in range(n)]
    return items


class _Matches:
    """Loads each match file once (lazily, so every DataLoader worker reads only what it needs)."""

    def __init__(self):
        self.cache: dict[Path, dict] = {}

    def __call__(self, path: Path) -> dict:
        if path not in self.cache:
            data = np.load(path.with_suffix(".npz"), allow_pickle=False)
            self.cache[path] = {"table": pd.read_csv(path.with_suffix(".csv")),
                                "keypoints": data["keypoints"], "boxes": data["boxes"],
                                "jpeg": data["jpeg"], "offsets": data["offsets"]}
        return self.cache[path]


class _Strokes(Dataset):
    def __init__(self, items: list[tuple[Path, int]], augment: bool = False, seed: int = 0):
        self.items, self.augment, self.seed, self.epoch = list(items), augment, seed, 0
        self.matches = _Matches()
        self.labels = np.array([int(self.matches(p)["table"]["label"].iloc[i]) for p, i in self.items], np.int64)
        self.stroke_ids = [str(self.matches(p)["table"]["stroke_id"].iloc[i]) for p, i in self.items]
        self.match_ids = [p.name for p, _ in self.items]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def rng(self, index: int) -> np.random.Generator:
        return np.random.default_rng(self.seed + index + self.epoch * EPOCH_STRIDE)

    def __len__(self) -> int:
        return len(self.items)


class PoseStrokes(_Strokes):
    """(hitter pose sequence float32 (32, 51), label, stroke_id); mirrored with p = 0.5 when augmenting."""

    def __init__(self, items, augment: bool = False, seed: int = 0):
        super().__init__(items, augment, seed)
        self.features = np.stack([normalize_pose(self.matches(p)["keypoints"][i].astype(np.float32),
                                                 self.matches(p)["boxes"][i].astype(np.float32))
                                  for p, i in self.items]) if self.items else np.zeros((0, 32, 17, 3), np.float32)
        self.matches.cache.clear()  # the features are all the pose model needs

    def __getitem__(self, index: int):
        x = self.features[index]
        if self.augment and self.rng(index).random() < 0.5:
            x = flip_pose(x)
        return x.reshape(x.shape[0], -1).astype(np.float32), int(self.labels[index]), self.stroke_ids[index]


class ClipStrokes(_Strokes):
    """(hitter clip float32 (3, 16, 112, 112), Kinetics-normalised, label, stroke_id).

    Augmenting: a random 112 px crop and a horizontal flip with p = 0.5; otherwise the centre crop.
    """

    def __getitem__(self, index: int):
        path, i = self.items[index]
        m = self.matches(path)
        jpeg, offsets = m["jpeg"], m["offsets"]
        frames = np.stack([cv2.cvtColor(cv2.imdecode(jpeg[offsets[j]:offsets[j + 1]], cv2.IMREAD_COLOR),
                                        cv2.COLOR_BGR2RGB) for j in range(i * CLIP_FRAMES, (i + 1) * CLIP_FRAMES)])
        size = frames.shape[1]
        if self.augment:
            rng = self.rng(index)
            top, left = rng.integers(0, size - CLIP_PX + 1, size=2)
            flip = rng.random() < 0.5
        else:
            top = left = (size - CLIP_PX) // 2
            flip = False
        return clip_input(frames, top, left, flip), int(self.labels[index]), self.stroke_ids[index]


def clip_input(frames: np.ndarray, top: int | None = None, left: int | None = None, flip: bool = False) -> np.ndarray:
    """(16, H, W, 3) RGB uint8 crops -> (3, 16, 112, 112) float32, Kinetics-normalised (centre crop by default)."""
    size = frames.shape[1]
    top = (size - CLIP_PX) // 2 if top is None else top
    left = (size - CLIP_PX) // 2 if left is None else left
    frames = frames[:, top:top + CLIP_PX, left:left + CLIP_PX]
    if flip:
        frames = frames[:, :, ::-1]
    x = (frames.astype(np.float32) / 255.0 - KINETICS_MEAN) / KINETICS_STD
    return np.ascontiguousarray(x.transpose(3, 0, 1, 2))


def class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse class frequency, scaled so the classes present average 1 (absent classes get 0)."""
    counts = np.bincount(np.asarray(labels, np.int64), minlength=n_classes).astype(np.float64)
    w = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
    w = w / w[counts > 0].mean()
    return torch.tensor(w, dtype=torch.float32)
