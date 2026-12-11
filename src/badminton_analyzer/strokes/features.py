"""Hitter-centred crops for the video model and normalised pose sequences for the pose model."""
import cv2
import numpy as np

CROP_SCALE = 1.5
CROP_PX = 128
LEFT_HIP, RIGHT_HIP = 11, 12
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


def crop_square(frame: np.ndarray, bbox: np.ndarray, scale: float = CROP_SCALE, out_px: int = CROP_PX) -> np.ndarray:
    """Square crop centred on the box (side = scale * longest box side); outside the frame is zero-padded."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    side = max(1, int(round(scale * max(x2 - x1, y2 - y1))))
    left = int(round((x1 + x2) / 2 - side / 2))
    top = int(round((y1 + y2) / 2 - side / 2))
    canvas = np.zeros((side, side, frame.shape[2]), frame.dtype)
    h, w = frame.shape[:2]
    sx1, sy1, sx2, sy2 = max(left, 0), max(top, 0), min(left + side, w), min(top + side, h)
    if sx2 > sx1 and sy2 > sy1:
        canvas[sy1 - top : sy2 - top, sx1 - left : sx2 - left] = frame[sy1:sy2, sx1:sx2]
    interp = cv2.INTER_AREA if side > out_px else cv2.INTER_LINEAR
    return cv2.resize(canvas, (out_px, out_px), interpolation=interp)


def normalize_pose(kpts: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """(T,17,3) keypoints -> x, y relative to the hip midpoint in box heights, confidence kept.

    Frames without a hitter (NaN box or hips) become all zeros.
    """
    kpts = np.asarray(kpts, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64)
    out = np.zeros(kpts.shape, np.float32)
    hip = kpts[:, [LEFT_HIP, RIGHT_HIP], :2].mean(axis=1)  # (T, 2)
    height = boxes[:, 3] - boxes[:, 1]
    valid = np.isfinite(hip).all(axis=1) & np.isfinite(height) & (height > 0)
    out[valid, :, :2] = (kpts[valid, :, :2] - hip[valid, None, :]) / height[valid, None, None]
    out[valid, :, 2] = kpts[valid, :, 2]
    return np.nan_to_num(out, nan=0.0)


def flip_pose(features: np.ndarray) -> np.ndarray:
    """Mirror a normalised pose sequence horizontally: negate x and swap left/right keypoints."""
    out = np.array(features, dtype=np.float32, copy=True)
    out[..., 0] *= -1
    for a, b in FLIP_PAIRS:
        out[..., [a, b], :] = out[..., [b, a], :]
    return out
