"""A whole match as plain data for the full-match page (dashboard/matches_page.py). Player a is the match winner.

The score, the winner of each rally and which player is on which side come from ShuttleSet's hand labels; positions,
distances and shots from the video analysis.
"""
import numpy as np
import pandas as pd

from badminton_analyzer.analytics.style import SHOT_NAMES
from badminton_analyzer.court import NET_Y_M
from badminton_analyzer.stats import SMOOTH_S, running_distance

STEP_S = 0.1  # between two positions of a path
CM = 100  # positions are whole centimetres


def match_parts(rallies: pd.DataFrame) -> pd.Series:
    """The stretches played from the same ends: each game, and the third from when the leader has 11."""
    before = rallies[["score_a", "score_b"]].to_numpy() - np.stack([rallies.won == "a", rallies.won == "b"], axis=1)
    late = (rallies.set_id == "set3") & (before.max(axis=1) >= 11)
    return rallies.set_id.where(~late, "set3 after 11")


def who_is_near(rallies: pd.DataFrame, strokes: pd.DataFrame) -> pd.Series:
    """a or b for each rally: the side most labelled hitter positions of its part of the match speak for."""
    s = strokes.dropna(subset=["hitter_y"]).merge(rallies[["set_id", "rally"]].assign(part=match_parts(rallies)), on=["set_id", "rally"])
    a_near = ((s.side == "A") == (s.hitter_y > NET_Y_M)).groupby(s.part).mean() > 0.5
    return match_parts(rallies).map(a_near).map({True: "a", False: "b"})


def _path(frames: pd.DataFrame, pid: str, fps: float) -> list:
    seen = frames[f"{pid}_detected"].to_numpy(bool)
    xy = frames[[f"{pid}_court_x", f"{pid}_court_y"]].to_numpy(float, copy=True)
    xy[~seen] = np.nan
    raw = pd.DataFrame(xy)  # smoothed over full windows only, as distances are
    smooth = raw.rolling(max(1, round(SMOOTH_S * fps)), center=True).median().fillna(raw).to_numpy()
    n = int(np.floor((len(frames) - 1) / fps / STEP_S + 1e-6)) + 1
    at = np.minimum(np.round(np.arange(n) * STEP_S * fps).astype(int), len(frames) - 1)
    return [[round(x * CM), round(y * CM)] if np.isfinite([x, y]).all() else None for x, y in smooth[at]]


def rally_view(frames: pd.DataFrame, fps: float, hits: pd.DataFrame, names: list[str], near: str) -> dict:
    """One rally. Lists of two are player a, then player b; ``near`` says which of them is on the camera's side."""
    side = {near: "near", "b" if near == "a" else "a": "far"}
    by = {side["a"]: 0, side["b"]: 1}
    rows = frames.set_index("frame")
    shots = []
    for f, hitter, name in zip(hits["hit_frame"], hits["hitter"], names):
        x, y = rows.at[f, f"{hitter}_court_x"], rows.at[f, f"{hitter}_court_y"]
        shots.append({"at": round(float(f / fps), 2), "by": by[hitter], "name": SHOT_NAMES.get(name, name),
                      "court": [round(x * CM), round(y * CM)] if np.isfinite([x, y]).all() else None})
    order = (side["a"], side["b"])
    return {"near": near, "seconds": round((len(frames) - 1) / fps, 1), "shots": shots,
            "metres": [round(float(running_distance(frames, p, fps)[-1]), 1) for p in order],
            "seen": [round(float(frames[f"{p}_detected"].mean()), 2) for p in order],
            "paths": [_path(frames, p, fps) for p in order]}
