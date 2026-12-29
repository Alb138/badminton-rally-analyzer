"""Write the tables the match explorer reads (dashboard/data) from ShuttleSet's labels.

Usage: uv run python scripts/build_dashboard_data.py [--data configs/data.yaml]
       [--players configs/shuttleset_players.yaml] [--out dashboard/data]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

from badminton_analyzer.analytics.tables import RALLY_KEYS, build_rallies, build_strokes, load_events
from badminton_analyzer.data.shuttleset import load_shot_class_map, load_shuttleset_strokes

ROOT = Path(__file__).resolve().parents[1]
STROKE_COLUMNS = ["match_id", "event", "hitter", "opponent", "stroke", "shot", "land_x", "land_y", "hitter_y"]
RALLY_COLUMNS = [*RALLY_KEYS, "event", "match_winner", "match_loser", "winner", "ending", "ender", "length", "score_a", "score_b"]
ROUNDS = {"Finals": "final", "Semi-finals": "semi-final", "Quarter-finals": "quarter-final", "Group-Stage": "group stage"}


def set_scores(strokes: pd.DataFrame) -> pd.DataFrame:
    """The last labelled score of each set, match winner first."""
    return strokes[strokes["last"]].groupby(["match_id", "set_id"])[["score_a", "score_b"]].last()


def set_score(a: int, b: int) -> str:
    """"21-15", or "20-5*" when the labels stop before the set is over."""
    high, low = max(a, b), min(a, b)
    over = (high == 21 and low <= 19) or (21 < high < 30 and high - low == 2) or (high == 30 and low in (28, 29))
    return f"{a}-{b}" + ("" if over else "*")


def tournament(row) -> str:
    name = str(row.tournament).replace("HSBC BWF ", "").title()
    return name if name[-4:].isdigit() else f"{name} {row.year}"


def match_round(row) -> str:
    """ShuttleSet lists quarter-finals for the World Tour Finals, which go from groups straight to semi-finals."""
    if row["round"] == "Quarter-finals" and "TOUR FINALS" in str(row.tournament).upper():
        return ROUNDS["Group-Stage"]
    return ROUNDS[row["round"]]


def match_list(matches: pd.DataFrame, strokes: pd.DataFrame) -> pd.DataFrame:
    """One row per match, newest first: who, where, when and the set scores."""
    scores = set_scores(strokes)
    rows = []
    for _, m in matches[matches.video.isin(strokes.match_id)].iterrows():
        sets = scores.loc[m.video]
        rows.append({"match_id": m.video, "event": strokes.event[strokes.match_id == m.video].iloc[0], "winner": m.winner,
                     "loser": m.loser, "tournament": tournament(m), "round": match_round(m),
                     "date": f"{m.year}-{m.month:02d}-{m.day:02d}",
                     "score": ", ".join(set_score(a, b) for a, b in sets.itertuples(index=False))})
    return pd.DataFrame(rows).sort_values(["date", "match_id"], ascending=[False, True], ignore_index=True)


def build(raw: pd.DataFrame, matches: pd.DataFrame, homography: pd.DataFrame, class_map: dict[str, str],
          events: dict[str, str]) -> dict[str, pd.DataFrame]:
    strokes = build_strokes(raw, matches, homography, class_map, events)
    after = strokes.loc[strokes["last"], [*RALLY_KEYS, "score_a", "score_b"]]
    rallies = build_rallies(strokes).merge(after, on=RALLY_KEYS, how="left", validate="one_to_one")
    small = strokes[STROKE_COLUMNS].astype({"land_x": "float32", "land_y": "float32", "hitter_y": "float32", "stroke": "int16"})
    return {"strokes": small, "rallies": rallies[RALLY_COLUMNS], "matches": match_list(matches, strokes)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--players", type=Path, default=ROOT / "configs" / "shuttleset_players.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "dashboard" / "data")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.data.read_text(encoding="utf-8"))["shuttleset"]
    match_csv = ROOT / cfg["match_csv"]  # an absolute path replaces ROOT
    tables = build(load_shuttleset_strokes(ROOT / cfg["root"]), pd.read_csv(match_csv),
                   pd.read_csv(match_csv.parent / "homography.csv"), load_shot_class_map(ROOT / cfg["class_map"]),
                   load_events(a.players))
    a.out.mkdir(parents=True, exist_ok=True)
    tables["strokes"].to_parquet(a.out / "strokes.parquet", index=False)
    tables["rallies"].to_parquet(a.out / "rallies.parquet", index=False)
    tables["matches"].to_csv(a.out / "matches.csv", index=False, lineterminator="\n")
    for name, table in tables.items():
        print(f"{name}: {len(table):,} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
