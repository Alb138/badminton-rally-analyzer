"""Reading video metadata and frames with OpenCV."""
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMeta:
    fps: float
    n_frames: int
    width: int
    height: int


def _open(path: Path) -> cv2.VideoCapture:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"video not found: {path}")
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)  # on Windows, the fallback can hang on a file without pictures
    if not cap.isOpened():
        raise ValueError(f"OpenCV cannot open video: {path}")
    return cap


def read_video_meta(path: Path) -> VideoMeta:
    cap = _open(path)
    try:
        return VideoMeta(
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()


def iter_frames(path: Path) -> Iterator[np.ndarray]:
    """Yield frames in BGR order."""
    cap = _open(path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def count_frames(path: Path, stop_at: int) -> int:
    """Frames that can really be read, counting no further than ``stop_at``. Containers can misstate their length."""
    cap = _open(path)
    n = 0
    try:
        while n < stop_at and cap.grab():
            n += 1
    finally:
        cap.release()
    return n


def read_frames(path: Path, wanted) -> dict[int, np.ndarray]:
    """Only the wanted frames, by index, in one forward pass; indices past the end are left out."""
    wanted = {int(i) for i in wanted if i >= 0}
    cap = _open(path)
    out: dict[int, np.ndarray] = {}
    try:
        for i in range(max(wanted, default=-1) + 1):
            if not cap.grab():
                break
            if i in wanted:  # decoding to an image is the slow part, so only wanted frames get it
                ok, frame = cap.retrieve()
                if ok:
                    out[i] = frame
    finally:
        cap.release()
    return out
