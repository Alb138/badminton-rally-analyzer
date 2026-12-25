"""Score the pipeline's player positions against ShuttleSet's labelled positions at each hit.

The pipeline's own detection step runs on each labelled hit frame, so a player it misses, or a wrong person
it picks, counts as the pipeline would make it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from badminton_analyzer.court import COURT_LENGTH_M, CourtCalibration, image_to_court
from badminton_analyzer.hit_eval import calibration_from_corners, hitter_side
from badminton_analyzer.pose import assign_players, foot_point
from badminton_analyzer.strokes.extract import LABEL_SIZE
from badminton_analyzer.strokes.table import annotation_fps, video_frame
from badminton_analyzer.video_io import read_frames, read_video_meta

DEPTH_BINS = (("under 1", -np.inf, 1), ("1-2", 1, 2), ("2-3", 2, 3), ("3-4", 3, 4), ("4-5", 4, 5),
              ("5 or more", 5, np.inf))
POSITION_COLUMNS = ["match_id", "set_id", "rally", "frame", "side", "label_x", "label_y", "x", "y"]


def labelled_positions(rally: pd.DataFrame, ann_fps: float, clip_start_s: float, clip_fps: float,
                       calibration: CourtCalibration, width: int, height: int
                       ) -> tuple[pd.DataFrame, dict[str, int]]:
    """Both players' labelled court positions (metres) at each hit, by the side of the net they stand on.

    Hits with a missing position, or with both players labelled on one side, are left out and counted.
    """
    scale = [width / LABEL_SIZE[0], height / LABEL_SIZE[1]]
    who = {p: image_to_court(calibration, rally[[f"{p}_location_x", f"{p}_location_y"]].to_numpy(float) * scale)
           for p in ("player", "opponent")}
    rows, left_out = [], {"no_position": 0, "same_side": 0}
    for frame_num, hitter, opponent in zip(rally["frame_num"], who["player"], who["opponent"]):
        sides = {hitter_side(hitter[1]): hitter, hitter_side(opponent[1]): opponent}
        if set(sides) != {"near", "far"}:
            left_out["no_position" if "" in sides else "same_side"] += 1
            continue
        frame = video_frame(frame_num - clip_start_s * ann_fps, ann_fps, clip_fps)
        rows += [{"frame": frame, "side": side, "label_x": xy[0], "label_y": xy[1]} for side, xy in sides.items()]
    return pd.DataFrame(rows, columns=["frame", "side", "label_x", "label_y"]), left_out


def evaluate_positions(manifest: pd.DataFrame, clips_root: Path, strokes: pd.DataFrame, homography: pd.DataFrame,
                       pose, cfg, progress=print, batch: int = 8) -> tuple[pd.DataFrame, dict]:
    """One row per player per labelled hit (x, y NaN when not detected), and what was left out.

    The second value holds the hits in the clips that ran, how many were left out and why, and the failed clips.
    """
    fps_of = {m: annotation_fps(g) for m, g in strokes.groupby("match_id")}
    margins = float(cfg.pose["side_margin_m"]), float(cfg.pose["end_margin_m"])
    parts = []
    info = {"failed_clips": [], "hits": 0, "left_out": {"no_position": 0, "same_side": 0, "past_end": 0}}
    clips = manifest[manifest["status"] == "ok"]
    for n, r in enumerate(clips.itertuples(index=False), start=1):
        clip = Path(clips_root) / r.file
        try:
            meta = read_video_meta(clip)
            cal = calibration_from_corners(homography.loc[r.match_id], meta.width, meta.height)
            rally = strokes[(strokes["match_id"] == r.match_id) & (strokes["set_id"] == r.set_id)
                            & (strokes["rally"] == r.rally)]
            t, left_out = labelled_positions(rally, fps_of[r.match_id], r.start_s, meta.fps, cal, meta.width, meta.height)
            images = read_frames(clip, t["frame"].unique())
        except (OSError, ValueError, KeyError) as exc:  # one bad clip shouldn't end the run; it is reported
            info["failed_clips"].append(f"{r.file}: {type(exc).__name__}")
            continue
        info["hits"] += len(rally)
        usable = t["frame"].isin(images)  # a hit past the clip's last frame can't be scored
        for reason, count in {**left_out, "past_end": int((~usable).sum()) // 2}.items():
            info["left_out"][reason] += count
        t = t[usable]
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
    return rows[POSITION_COLUMNS], info


def score_positions(rows: pd.DataFrame) -> dict:
    """How often the player was found, and how far the found position is from the label, in metres.

    `within_1m` is over the positions where the player was found, `found_within_1m` over every labelled one.
    `away_m` is the typical offset away from the camera: positive when players are placed too far from it.
    """
    err = np.hypot(rows["x"] - rows["label_x"], rows["y"] - rows["label_y"]).dropna()
    nan = float("nan")
    return {"n": len(rows), "seen": len(err) / len(rows) if len(rows) else nan,
            "median_m": float(err.median()) if len(err) else nan,
            "p90_m": float(err.quantile(0.9)) if len(err) else nan,
            "within_1m": float((err <= 1).mean()) if len(err) else nan,
            "found_within_1m": float((err <= 1).sum() / len(rows)) if len(rows) else nan,
            "away_m": float((rows["label_y"] - rows["y"]).median()) if len(err) else nan}


def by_depth(rows: pd.DataFrame) -> pd.DataFrame:
    """Share found and offset away from the camera, by how far from their own back line the player was labelled."""
    depth = rows["label_y"].where(rows["side"] == "far", COURT_LENGTH_M - rows["label_y"])
    out = []
    for name, low, high in DEPTH_BINS:
        row = {"metres": name}
        for side in ("near", "far"):
            s = score_positions(rows[(rows["side"] == side) & (depth >= low) & (depth < high)])
            row |= {f"{side}_n": s["n"], f"{side}_found": s["seen"], f"{side}_away_m": s["away_m"]}
        out.append(row)
    return pd.DataFrame(out)


def movement(rows: pd.DataFrame) -> dict:
    """Straight-line movement between consecutive hits, labelled against found, where both positions were found."""
    rally = ["match_id", "set_id", "rally"]
    steps = rows.sort_values([*rally, "side", "frame"]).groupby([*rally, "side"])[["label_x", "label_y", "x", "y"]].diff()
    steps = steps.dropna()
    return {"pairs": len(steps), "label_m": float(np.hypot(steps["label_x"], steps["label_y"]).sum()),
            "found_m": float(np.hypot(steps["x"], steps["y"]).sum())}
