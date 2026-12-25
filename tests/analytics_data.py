"""Small hand-made ShuttleSet tables for the analytics tests."""
import numpy as np
import pandas as pd

# Court corners at 1 px = 1 cm, so a pixel (x, y) is (x / 100, y / 100) metres.
CORNERS_PX = {"upleft_x": 0.0, "upright_x": 610.0, "downright_x": 610.0, "downleft_x": 0.0,
              "upleft_y": 0.0, "upright_y": 0.0, "downright_y": 1340.0, "downleft_y": 1340.0}


def raw_rally(match, set_id, rally, hitters, score_after, lose_reason=None, getpoint=None, types=None,
              landing_px=(305, 335), location_px=(305, 1000)) -> list[dict]:
    """One raw ShuttleSet stroke row per letter of `hitters` ("ABA"); the end labels go on the last stroke."""
    types = types or ["發短球"] + ["殺球"] * (len(hitters) - 1)
    land = landing_px if landing_px is not None else (np.nan, np.nan)
    loc = location_px if location_px is not None else (np.nan, np.nan)
    rows = []
    for i, player in enumerate(hitters):
        is_last = i == len(hitters) - 1
        rows.append({
            "match_id": match, "set_id": set_id, "rally": rally, "ball_round": float(i + 1),
            "time": "00:00:01", "frame_num": float(100 + i), "roundscore_A": score_after[0],
            "roundscore_B": score_after[1], "player": player, "server": 1 if i == 0 else (3 if is_last else 2),
            "type": types[i], "backhand": np.nan, "landing_x": land[0], "landing_y": land[1],
            "player_location_x": loc[0], "player_location_y": loc[1],
            "lose_reason": lose_reason if is_last else np.nan, "getpoint_player": getpoint if is_last else np.nan,
        })
    return rows


def raw_frame(rallies: list[list[dict]]) -> pd.DataFrame:
    return pd.DataFrame([row for rally in rallies for row in rally])


def matches_frame(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["video", "winner", "loser"])


def homography_frame(match_ids) -> pd.DataFrame:
    return pd.DataFrame([{"video": m, **CORNERS_PX} for m in match_ids])


RALLY_DEFAULTS = {
    "match_id": "M1", "set_id": "set1", "event": "MS", "match_winner": "P1", "match_loser": "P2",
    "server": "P1", "receiver": "P2", "winner": "P1", "score_a_before": 0, "score_b_before": 0, "length": 5,
    "ending": "winner", "ending_issue": "", "complete": True, "ender": "P1", "last_shot": "smash", "serve_kind": "short",
}


def rally_rows(**columns) -> pd.DataFrame:
    """A rally table like build_rallies' output: list values set one rally each, scalars set every rally."""
    n = max([len(v) for v in columns.values() if isinstance(v, list)], default=1)
    data = {k: columns.get(k, v) for k, v in RALLY_DEFAULTS.items()}
    data["rally"] = columns.get("rally", list(range(1, n + 1)))
    data = {k: v if isinstance(v, list) else [v] * n for k, v in data.items()}
    return pd.DataFrame(data)[["match_id", "set_id", "rally", *[k for k in RALLY_DEFAULTS if k not in
                                                               ("match_id", "set_id")]]]
