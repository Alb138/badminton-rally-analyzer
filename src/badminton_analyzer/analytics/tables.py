"""Stroke and rally tables from ShuttleSet's labels, with positions in court metres.

Side A of every ShuttleSet match is the match winner (checked on all 44 matches), so A and B map to
match.csv's `winner` and `loser`.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from badminton_analyzer.court import image_to_court
from badminton_analyzer.data.shuttleset import EXCLUDE
from badminton_analyzer.hit_eval import calibration_from_corners
from badminton_analyzer.strokes.extract import LABEL_SIZE

EVENTS = ("MS", "WS")
ENDINGS = ("winner", "out", "net", "short", "other")
ERRORS = ("out", "net", "short")
UNKNOWN = "unknown"
LOSE_REASON_ENDING = {
    "對手落地致勝": "winner",  # the opponent's shot landed in
    "出界": "out",
    "掛網": "net",  # hit the net and fell on the hitter's side
    "未過網": "short",  # didn't reach the net
    "落點判斷失誤": "other",  # let a shot drop, judging it out
    "對手落地判斷失誤": "other",
    "犯規": "other",  # a fault
}
SERVE_KIND = {"發短球": "short", "發長球": "long"}
RALLY_KEYS = ["match_id", "set_id", "rally"]


def load_events(path: Path) -> dict[str, str]:
    events = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    bad = sorted(f"{k}: {v}" for k, v in events.items() if v not in EVENTS)
    if bad:
        raise ValueError(f"events in {path} must be MS or WS: {', '.join(bad)}")
    return {str(k): str(v) for k, v in events.items()}


def _check(raw: pd.DataFrame, matches: pd.DataFrame, homography: pd.DataFrame, class_map: dict[str, str],
           events: dict[str, str]) -> None:
    unmapped = sorted(set(raw["type"].astype(str)) - set(class_map))
    if unmapped:
        raise ValueError(f"raw shot types missing from the class map: {', '.join(unmapped)}")
    ids = set(raw["match_id"])
    for name, table in (("match.csv", matches), ("homography.csv", homography)):
        missing = sorted(ids - set(table.index))
        if missing:
            raise ValueError(f"matches missing from {name}: {', '.join(missing)}")
    players = set(matches.loc[sorted(ids), "winner"]) | set(matches.loc[sorted(ids), "loser"])
    missing = sorted(players - set(events))
    if missing:
        raise ValueError(f"players with no event: {', '.join(missing)}")


def build_strokes(raw: pd.DataFrame, matches: pd.DataFrame, homography: pd.DataFrame, class_map: dict[str, str],
                  events: dict[str, str]) -> pd.DataFrame:
    """One row per stroke: names for both sides, the merged shot type, and positions in court metres."""
    matches, homography = matches.set_index("video"), homography.set_index("video")
    _check(raw, matches, homography, class_map, events)
    # One ShuttleSet stroke row is repeated exactly (same rally, stroke number and frame): keep one.
    df = raw.drop_duplicates([*RALLY_KEYS, "ball_round", "frame_num"])
    df = df.sort_values([*RALLY_KEYS, "ball_round", "frame_num"]).reset_index(drop=True)
    winner, loser = df.match_id.map(matches.winner), df.match_id.map(matches.loser)
    is_a = df.player == "A"
    stroke = df.ball_round.astype(int)
    shot = df.type.astype(str).map(class_map).replace(EXCLUDE, UNKNOWN)
    shot[stroke == 1] = "serve"  # serves are the first stroke, whatever ShuttleSet could label them

    out = pd.DataFrame({
        "match_id": df.match_id, "set_id": df.set_id, "rally": df.rally.astype(int), "stroke": stroke,
        "side": df.player, "hitter": np.where(is_a, winner, loser), "opponent": np.where(is_a, loser, winner),
    })
    out["event"] = winner.map(events)
    out["raw_type"] = df.type.astype(str)
    out["shot"] = shot
    out["backhand"] = df.backhand.fillna(0).astype(bool)
    for col in ("land_x", "land_y", "hitter_x", "hitter_y"):
        out[col] = np.nan
    for match_id, idx in df.groupby("match_id").groups.items():
        cal = calibration_from_corners(homography.loc[match_id], *LABEL_SIZE)
        rows = df.loc[idx]
        out.loc[idx, ["land_x", "land_y"]] = image_to_court(cal, rows[["landing_x", "landing_y"]].to_numpy(float))
        out.loc[idx, ["hitter_x", "hitter_y"]] = image_to_court(
            cal, rows[["player_location_x", "player_location_y"]].to_numpy(float))
    out["score_a"], out["score_b"] = df.roundscore_A.astype(int), df.roundscore_B.astype(int)
    out["lose_reason"], out["getpoint"] = df.lose_reason, df.getpoint_player
    out["last"] = df.ball_round == df.groupby(RALLY_KEYS).ball_round.transform("max")
    return out


def build_rallies(strokes: pd.DataFrame) -> pd.DataFrame:
    """One row per rally: server, winner, the score before it, its length and how it ended."""
    groups = strokes.groupby(RALLY_KEYS, sort=True)
    first = strokes.loc[groups.stroke.idxmin()].set_index(RALLY_KEYS)
    last = strokes.loc[groups.stroke.idxmax()].set_index(RALLY_KEYS)
    unknown_reasons = sorted(set(last.lose_reason.dropna()) - set(LOSE_REASON_ENDING))
    if unknown_reasons:
        raise ValueError(f"unknown end reasons: {', '.join(unknown_reasons)}")

    a_is_hitter = last.side == "A"
    match_winner = pd.Series(np.where(a_is_hitter, last.hitter, last.opponent), index=last.index)
    match_loser = pd.Series(np.where(a_is_hitter, last.opponent, last.hitter), index=last.index)
    sets = last.groupby(level=["match_id", "set_id"])
    before_a = sets.score_a.shift(1, fill_value=0)
    before_b = sets.score_b.shift(1, fill_value=0)
    gain_a, gain_b = last.score_a - before_a, last.score_b - before_b
    side = pd.Series(np.select([(gain_a == 1) & (gain_b == 0), (gain_b == 1) & (gain_a == 0)], ["A", "B"], ""),
                     index=last.index)
    side = side.where(side != "", last.getpoint.where(last.getpoint.isin(["A", "B"]), ""))
    winner = pd.Series(np.where(side == "A", match_winner, np.where(side == "B", match_loser, None)),
                       index=last.index, dtype=object)

    ending = last.lose_reason.map(LOSE_REASON_ENDING)
    ender = last.hitter
    missing = ending.isna()
    conflict = ~missing & (winner.isna() | ((ending == "winner") & (ender != winner))
                           | (ending.isin(ERRORS) & (ender == winner)))

    rallies = pd.DataFrame({
        "event": last.event, "match_winner": match_winner, "match_loser": match_loser,
        "server": first.hitter, "receiver": first.opponent, "winner": winner,
        "score_a_before": before_a, "score_b_before": before_b, "length": groups.size(),
        "ending": ending.where(~(missing | conflict), UNKNOWN),
        "ending_issue": np.select([missing, conflict], ["missing", "conflict"], ""),
        "complete": ~missing,  # with no recorded ending the labels may stop early (158 hold only the serve)
        "ender": ender, "last_shot": last.shot, "serve_kind": first.raw_type.map(SERVE_KIND).fillna(UNKNOWN),
    })
    return rallies.reset_index()


def unlabelled_points(strokes: pd.DataFrame, rallies: pd.DataFrame) -> pd.DataFrame:
    """Per event: points in the final set scores, labelled rallies, and the points no labelled rally explains."""
    finals = strokes[strokes["last"]].groupby(["match_id", "set_id"]).tail(1)
    points = (finals.score_a + finals.score_b).groupby(finals.event).sum()
    labelled = rallies.groupby("event").size()
    out = pd.DataFrame({"points": points, "rallies": labelled}).fillna(0).astype(int)
    out["unlabelled"] = out.points - out.rallies
    return out.rename_axis("event").reset_index()
