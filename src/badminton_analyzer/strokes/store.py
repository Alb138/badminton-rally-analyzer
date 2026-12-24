"""Per-match stroke files: <name>.npz (pose arrays + JPEG clips, no pickle) and <name>.csv (stroke rows)."""
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CLIP_FRAMES = 16
JPEG_QUALITY = 90


def save_match(path: Path, table: pd.DataFrame, keypoints: np.ndarray, boxes: np.ndarray,
               clips: list[list[np.ndarray]], quality: int = JPEG_QUALITY) -> None:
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


def merge_matches(parts: list[Path], out: Path) -> Path:
    """Concatenate several stroke files (e.g. one per rally clip) into one, without re-encoding the JPEGs."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tables, kps, boxes, jpegs, offsets = [], [], [], [], [np.zeros(1, np.int64)]
    base = 0
    for part in map(Path, parts):
        data = np.load(part.with_suffix(".npz"), allow_pickle=False)
        tables.append(pd.read_csv(part.with_suffix(".csv")))
        kps.append(data["keypoints"])
        boxes.append(data["boxes"])
        jpegs.append(data["jpeg"])
        offsets.append(data["offsets"][1:] + base)
        base += int(data["offsets"][-1])
    np.savez(out.with_suffix(".npz"),
             keypoints=np.concatenate(kps) if kps else np.zeros((0, 32, 17, 3), np.float16),
             boxes=np.concatenate(boxes) if boxes else np.zeros((0, 32, 4), np.float16),
             jpeg=np.concatenate(jpegs) if jpegs else np.zeros(0, np.uint8),
             offsets=np.concatenate(offsets).astype(np.int64))
    (pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()).to_csv(out.with_suffix(".csv"), index=False)
    return out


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
