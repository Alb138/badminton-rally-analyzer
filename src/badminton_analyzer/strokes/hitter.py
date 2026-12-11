"""Find the hitter among the people YOLOv8-pose detects, and follow them through a stroke window."""
import numpy as np

from badminton_analyzer.pose import PersonDetection, foot_point

MAX_PICK_PX = 150.0  # labelled location -> detection foot point
MAX_STEP_PX = 80.0  # foot movement allowed between neighbouring samples


def _nearest(dets: list[PersonDetection], xy: np.ndarray, max_px: float) -> PersonDetection | None:
    best, best_d = None, max_px
    for d in dets:
        dist = float(np.linalg.norm(foot_point(d) - xy))
        if dist <= best_d:
            best, best_d = d, dist
    return best


def pick_hitter(dets: list[PersonDetection], target_xy: tuple[float, float],
                max_px: float = MAX_PICK_PX) -> PersonDetection | None:
    """The detection whose feet are nearest the labelled hitter location, if close enough."""
    return _nearest(dets, np.asarray(target_xy, dtype=float), max_px)


def track_hitter(dets_per_frame: list[list[PersonDetection]], anchor_index: int, anchor: PersonDetection,
                 max_step_px: float = MAX_STEP_PX) -> list[PersonDetection | None]:
    """Follow the anchor forwards and backwards by nearest feet; frames with no match get None."""
    path: list[PersonDetection | None] = [None] * len(dets_per_frame)
    path[anchor_index] = anchor
    for step in (1, -1):
        ref = foot_point(anchor)
        i = anchor_index + step
        while 0 <= i < len(dets_per_frame):
            match = _nearest(dets_per_frame[i], ref, max_step_px)
            if match is not None:
                path[i] = match
                ref = foot_point(match)
            i += step
    return path
