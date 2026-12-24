"""ShuttleSet strokes as a table of labelled hits, with frame mapping and fixed time-grid windows."""
import numpy as np
import pandas as pd

from badminton_analyzer.data.shuttleset import MERGED_CLASSES, apply_class_map

N_SAMPLES = 32  # samples per stroke window
SAMPLE_STEP_S = 1 / 25  # time grid: (k - 16) / 25 s, i.e. +-0.64 s around the hit
CLIP_STRIDE = 2  # the video clip uses every 2nd sample (16 frames)
TABLE_COLUMNS = ["stroke_id", "match_id", "set_id", "rally", "ball_round", "frame_num", "ann_fps", "shot_class",
                 "label", "player", "player_x", "player_y"]


def _seconds(t: str) -> int:
    h, m, s = (int(v) for v in str(t).split(":"))
    return h * 3600 + m * 60 + s


def annotation_fps(strokes: pd.DataFrame) -> int:
    """Frame rate one match was annotated at, from its frame numbers against its timestamps."""
    secs = strokes["time"].map(_seconds)
    span_s = secs.max() - secs.min()
    if span_s <= 0:
        raise ValueError("need strokes at least one second apart to infer the annotation frame rate")
    return int(round((strokes["frame_num"].max() - strokes["frame_num"].min()) / span_s))


def _fill_locations(strokes: pd.DataFrame) -> pd.DataFrame:
    """Fill a missing hitter location from the same player's nearest stroke in the same rally."""
    out = strokes.copy()
    out["player_x"] = out["player_location_x"].astype(float)
    out["player_y"] = out["player_location_y"].astype(float)
    for _, rally in out.groupby(["match_id", "set_id", "rally"]):
        known = rally.dropna(subset=["player_x", "player_y"])
        for idx, row in rally[rally["player_x"].isna() | rally["player_y"].isna()].iterrows():
            same = known[known["player"] == row["player"]]
            if same.empty:
                continue
            nearest = same.loc[(same["ball_round"] - row["ball_round"]).abs().idxmin()]
            out.loc[idx, ["player_x", "player_y"]] = [nearest["player_x"], nearest["player_y"]]
    return out


def build_stroke_table(strokes: pd.DataFrame, class_map: dict[str, str]) -> pd.DataFrame:
    filled = _fill_locations(strokes)
    fps = {m: annotation_fps(g) for m, g in filled.groupby("match_id")}
    mapped = apply_class_map(filled, class_map)
    table = pd.DataFrame({
        "stroke_id": [f"{m}|{s}|{int(r)}|{int(b)}" for m, s, r, b in
                      zip(mapped["match_id"], mapped["set_id"], mapped["rally"], mapped["ball_round"])],
        "match_id": mapped["match_id"].to_numpy(),
        "set_id": mapped["set_id"].to_numpy(),
        "rally": mapped["rally"].astype(int).to_numpy(),
        "ball_round": mapped["ball_round"].astype(int).to_numpy(),
        "frame_num": mapped["frame_num"].astype(int).to_numpy(),
        "ann_fps": mapped["match_id"].map(fps).to_numpy(),
        "shot_class": mapped["shot_class"].to_numpy(),
        "label": mapped["shot_class"].map(MERGED_CLASSES.index).to_numpy(),
        "player": mapped["player"].to_numpy(),
        "player_x": mapped["player_x"].to_numpy(),
        "player_y": mapped["player_y"].to_numpy(),
    }, columns=TABLE_COLUMNS)
    return table.reset_index(drop=True)


def video_frame(frame_num: float, ann_fps: float, video_fps: float) -> int:
    return int(round(frame_num / ann_fps * video_fps))


def window_frames(hit_frame: int, video_fps: float) -> np.ndarray:
    """N_SAMPLES frame indices on the fixed time grid around the hit (same seconds at any fps)."""
    offsets_s = (np.arange(N_SAMPLES) - N_SAMPLES // 2) * SAMPLE_STEP_S
    return hit_frame + np.round(offsets_s * video_fps).astype(int)
