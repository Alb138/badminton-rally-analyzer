"""One rally's frames and shots as plain data for the interactive rally view (dashboard/rally_view)."""
import numpy as np
import pandas as pd

from badminton_analyzer.analytics.style import SHOT_NAMES
from badminton_analyzer.render import COCO_SKELETON, KPT_MIN_CONF
from badminton_analyzer.schema import PLAYER_IDS
from badminton_analyzer.stats import running_distance


def _point(x: float, y: float, digits: int | None = None) -> list | None:
    """Whole pixels, or metres to `digits`; None for a position that isn't known."""
    return [round(float(x), digits), round(float(y), digits)] if np.isfinite([x, y]).all() else None


def _joints(kpts) -> list:
    return [_point(x, y) if conf >= KPT_MIN_CONF else None for x, y, conf in np.asarray(kpts, dtype=float).reshape(17, 3)]


def _player(frames: pd.DataFrame, pid: str, fps: float) -> dict:
    f = frames[[c for c in frames.columns if c.startswith(f"{pid}_")]].rename(columns=lambda c: c[len(pid) + 1:])
    seen = [r if r.detected else None for r in f.itertuples(index=False)]
    return {"court": [r and _point(r.court_x, r.court_y, 2) for r in seen],
            "joints": [r and _joints(r.kpts) for r in seen],
            "head": [r and _point((r.x1 + r.x2) / 2, r.y1) for r in seen],  # where a shot's name goes
            "distance": [round(float(m), 2) for m in running_distance(frames, pid, fps)]}


def view_data(frames: pd.DataFrame, shots: pd.DataFrame, fps: float, size: tuple[int, int]) -> dict:
    shuttle = [_point(r.shuttle_x, r.shuttle_y) if r.shuttle_visible else None for r in frames.itertuples(index=False)]
    return {"fps": float(fps), "frames": len(frames), "width": size[0], "height": size[1],
            "bones": [list(b) for b in COCO_SKELETON], "shuttle": shuttle,
            "players": {pid: _player(frames, pid, fps) for pid in PLAYER_IDS},
            "shots": [{"frame": int(s.hit_frame), "player": str(s.hitter), "name": SHOT_NAMES.get(s.shot_type, str(s.shot_type)),
                       "court": _point(s.hitter_court_x, s.hitter_court_y, 2)} for s in shots.itertuples(index=False)]}
