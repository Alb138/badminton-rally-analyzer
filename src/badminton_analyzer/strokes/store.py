"""Per-match stroke files: <name>.npz (pose arrays + JPEG clips, no pickle) and <name>.csv (stroke rows)."""
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CLIP_FRAMES = 16


def save_match(path: Path, table: pd.DataFrame, keypoints: np.ndarray, boxes: np.ndarray,
               clips: list[list[np.ndarray]], quality: int = 90) -> None:
    """``clips`` holds CLIP_FRAMES BGR crops per stroke, in the same order as ``table``'s rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not (len(table) == len(keypoints) == len(boxes) == len(clips)):
        raise ValueError("table, keypoints, boxes and clips must describe the same strokes")
    chunks, offsets = [], [0]
    for clip in clips:
        if len(clip) != CLIP_FRAMES:
            raise ValueError(f"each clip needs {CLIP_FRAMES} frames, got {len(clip)}")
        for frame in clip:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise ValueError("JPEG encoding failed")
            chunks.append(buf.reshape(-1))
            offsets.append(offsets[-1] + buf.size)
    jpeg = np.concatenate(chunks) if chunks else np.zeros(0, np.uint8)
    np.savez(path.with_suffix(".npz"),
             keypoints=np.asarray(keypoints, np.float16).reshape(-1, 32, 17, 3),
             boxes=np.asarray(boxes, np.float16).reshape(-1, 32, 4),
             jpeg=jpeg.astype(np.uint8), offsets=np.asarray(offsets, np.int64))
    table.to_csv(path.with_suffix(".csv"), index=False)


def load_match(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, Callable[[int], np.ndarray]]:
    """(table, keypoints float32, boxes float32, clip(i) -> (16, H, W, 3) RGB uint8)."""
    path = Path(path)
    data = np.load(path.with_suffix(".npz"), allow_pickle=False)
    jpeg, offsets = data["jpeg"], data["offsets"]
    table = pd.read_csv(path.with_suffix(".csv"))

    def clip(i: int) -> np.ndarray:
        frames = []
        for j in range(i * CLIP_FRAMES, (i + 1) * CLIP_FRAMES):
            bgr = cv2.imdecode(jpeg[offsets[j] : offsets[j + 1]], cv2.IMREAD_COLOR)
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return np.stack(frames)

    return table, data["keypoints"].astype(np.float32), data["boxes"].astype(np.float32), clip
