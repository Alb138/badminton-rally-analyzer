"""Score the pipeline's player positions against ShuttleSet's labelled positions at each hit.

The pipeline's own detection step runs on each labelled hit frame, so a player it misses, or a wrong person
it picks, counts as the pipeline would make it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from badminton_analyzer.court import CourtCalibration, image_to_court
from badminton_analyzer.hit_eval import calibration_from_corners, hitter_side
from badminton_analyzer.pose import assign_players, foot_point
from badminton_analyzer.strokes.extract import LABEL_SIZE
from badminton_analyzer.strokes.table import annotation_fps, video_frame
from badminton_analyzer.video_io import read_frames, read_video_meta

POSITION_COLUMNS = ["match_id", "set_id", "rally", "frame", "side", "label_x", "label_y", "x", "y"]


def labelled_positions(rally: pd.DataFrame, ann_fps: float, clip_start_s: float, clip_fps: float,
                       calibration: CourtCalibration, width: int, height: int) -> pd.DataFrame:
    """Both players' labelled court positions (metres) at each hit, by the side of the net they stand on.

    Hits with a missing position, or with both players labelled on one side, are left out.
    """
    scale = [width / LABEL_SIZE[0], height / LABEL_SIZE[1]]
    who = {p: image_to_court(calibration, rally[[f"{p}_location_x", f"{p}_location_y"]].to_numpy(float) * scale)
           for p in ("player", "opponent")}
    rows = []
    for frame_num, hitter, opponent in zip(rally["frame_num"], who["player"], who["opponent"]):
        sides = {hitter_side(hitter[1]): hitter, hitter_side(opponent[1]): opponent}
        if set(sides) != {"near", "far"}:
            continue
        frame = video_frame(frame_num - clip_start_s * ann_fps, ann_fps, clip_fps)
        rows += [{"frame": frame, "side": side, "label_x": xy[0], "label_y": xy[1]} for side, xy in sides.items()]
    return pd.DataFrame(rows, columns=["frame", "side", "label_x", "label_y"])


def evaluate_positions(manifest: pd.DataFrame, clips_root: Path, strokes: pd.DataFrame, homography: pd.DataFrame,
                       pose, cfg, progress=print, batch: int = 8) -> tuple[pd.DataFrame, list[str]]:
    """One row per player per labelled hit (x, y NaN when not detected), and the clips that couldn't be run."""
    fps_of = {m: annotation_fps(g) for m, g in strokes.groupby("match_id")}
    margins = float(cfg.pose["side_margin_m"]), float(cfg.pose["end_margin_m"])
    parts, failed = [], []
    clips = manifest[manifest["status"] == "ok"]
    for n, r in enumerate(clips.itertuples(index=False), start=1):
        clip = Path(clips_root) / r.file
        try:
            meta = read_video_meta(clip)
            cal = calibration_from_corners(homography.loc[r.match_id], meta.width, meta.height)
            rally = strokes[(strokes["match_id"] == r.match_id) & (strokes["set_id"] == r.set_id)
                            & (strokes["rally"] == r.rally)]
            t = labelled_positions(rally, fps_of[r.match_id], r.start_s, meta.fps, cal, meta.width, meta.height)
            images = read_frames(clip, t["frame"].unique())
        except (OSError, ValueError, KeyError) as exc:  # one bad clip shouldn't end the run; it is reported
            failed.append(f"{r.file}: {type(exc).__name__}")
            continue
        t = t[t["frame"].isin(images)]  # a hit past the clip's last frame can't be scored
        order, found = sorted(images), {}
        for start in range(0, len(order), batch):
            some = order[start:start + batch]
            for frame, dets in zip(some, pose.detect_batch([images[i] for i in some])):
                for side, det in assign_players(dets, cal, *margins).items():
                    if det is not None:
                        found[(frame, side)] = image_to_court(cal, foot_point(det)[None])[0]
        xy = np.array([found.get((f, s), (np.nan, np.nan)) for f, s in zip(t["frame"], t["side"])]).reshape(-1, 2)
        parts.append(t.assign(match_id=r.match_id, set_id=r.set_id, rally=r.rally, x=xy[:, 0], y=xy[:, 1]))
        if progress and n % 25 == 0:
            progress(f"{n}/{len(clips)} clips")
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=POSITION_COLUMNS)
    return rows[POSITION_COLUMNS], failed


def score_positions(rows: pd.DataFrame) -> dict:
    """How often the player was found, and how far the found position is from the label, in metres.

    `away_m` is the typical offset away from the camera: positive when players are placed too far from it.
    """
    err = np.hypot(rows["x"] - rows["label_x"], rows["y"] - rows["label_y"]).dropna()
    nan = float("nan")
    return {"n": len(rows), "seen": len(err) / len(rows) if len(rows) else nan,
            "median_m": float(err.median()) if len(err) else nan,
            "p90_m": float(err.quantile(0.9)) if len(err) else nan,
            "within_1m": float((err <= 1).mean()) if len(err) else nan,
            "away_m": float((rows["label_y"] - rows["y"]).median()) if len(err) else nan}
