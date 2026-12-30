"""Write the full-match page's data (dashboard/static/matches): one file per match and the list of them.

Usage: uv run python scripts/build_dashboard_matches.py --tables RUN/val RUN/test
Each folder is the output of `eval_hits.py run --tables`: hits_eval.csv and tables/. Hits and shot names are found again
from the tables with the current models. No videos or GPU needed.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import yaml

from badminton_analyzer.analytics.style import SHOT_NAMES
from badminton_analyzer.analytics.tables import build_strokes, load_events
from badminton_analyzer.data.shuttleset import load_shot_class_map, load_shuttleset_strokes
from badminton_analyzer.hit_eval import table_path
from badminton_analyzer.hits import find_hits
from badminton_analyzer.match_view import STEP_S, rally_view, who_is_near
from badminton_analyzer.pipeline import load_pipeline_config
from badminton_analyzer.shotmodels.path_model import WEIGHTS, load_model, name_shots
from badminton_analyzer.shotmodels.path_train import load_named_rallies, stroke_table, whole_chain
from badminton_analyzer.strokes.rallies import rally_windows

ROOT = Path(__file__).resolve().parents[1]


def slug(m) -> str:
    """"2019-11-10-momota-chou": the date and both family names, which ShuttleSet writes in capitals."""
    def family(player: str) -> str:
        return "-".join(w for w in player.split() if w.isupper() and len(w.strip(".")) > 1).lower() or player.split()[-1].lower()
    return f"{m.date}-{family(m.winner)}-{family(m.loser)}"


def build_match(m, url: str, starts: pd.Series, folder: Path, named: list, rows: pd.DataFrame, strokes: pd.DataFrame, rallies: pd.DataFrame,
                hit_params, net) -> dict:
    """``named`` are the match's rallies with labels, in the order of ``rows`` (its lines of hits_eval.csv). ``starts`` has the
    second of the full video at which each rally's clip was cut."""
    points, by_hand = rallies[rallies.match_id == m.match_id].copy(), strokes[strokes.match_id == m.match_id]
    points["won"] = points.winner.map({m.winner: "a", m.loser: "b"})
    points["near"] = who_is_near(points, by_hand)
    points = points.set_index(["set_id", "rally"])
    out, found = [], []
    for r, line in zip(named, rows.itertuples()):
        t = pd.read_parquet(table_path(folder / "tables", line.match_id, line.set_id, line.rally))
        fps = float(t["fps"].iloc[0])
        hits = find_hits(t, fps, int(t["height"].iloc[0]), hit_params)
        names = name_shots(net, r.track, [(int(f) // r.track.step, h) for f, h in zip(hits["hit_frame"], hits["hitter"])])
        p = points.loc[(line.set_id, int(line.rally))]
        out.append({"game": int(line.set_id[3:]), "rally": int(line.rally), "score": [int(p.score_a), int(p.score_b)],
                    "won": p.won if isinstance(p.won, str) else None,
                    "from": round(float(starts[line.set_id, int(line.rally)]), 2), **rally_view(t, fps, hits, names, p.near)})
        found.append({"pred_frames": " ".join(map(str, hits["hit_frame"])), "pred_hitters": " ".join(hits["hitter"])})
    out.sort(key=lambda r: (r["game"], r["rally"]))
    chain = whole_chain(named, pd.DataFrame(found), net)
    check = {k: chain[k] for k in ("labelled_strokes", "found", "named_right")}
    check["by_hand"] = [{SHOT_NAMES.get(k, k): int(n) for k, n in by_hand[by_hand.hitter == p].shot.value_counts().items()} for p in (m.winner, m.loser)]
    return {"video": parse_qs(urlparse(url).query)["v"][0], "players": [m.winner, m.loser], "games": m.score.split(", "), "step": STEP_S,
            "points": int(points.groupby(level=0)[["score_a", "score_b"]].last().to_numpy().sum()), "check": check, "rallies": out}


def build_folder(folder: Path, a) -> list[dict]:
    """Write the matches of one folder; returns their lines for matches.json."""
    cfg = yaml.safe_load(a.data.read_text(encoding="utf-8"))["shuttleset"]
    csv, class_map, raw = ROOT / cfg["match_csv"], load_shot_class_map(ROOT / cfg["class_map"]), load_shuttleset_strokes(ROOT / cfg["root"])
    strokes = build_strokes(raw, pd.read_csv(csv), pd.read_csv(csv.parent / "homography.csv"), class_map,
                            load_events(ROOT / "configs" / "shuttleset_players.yaml"))
    rallies, matches = pd.read_parquet(ROOT / "dashboard" / "data" / "rallies.parquet"), pd.read_csv(ROOT / "dashboard" / "data" / "matches.csv")
    hit_params, net = load_pipeline_config(a.config).hits, load_model(str(WEIGHTS))
    rows = pd.read_csv(folder / "hits_eval.csv", dtype=str, keep_default_na=False)
    rows = rows[rows["error"] == ""].reset_index(drop=True)
    named = load_named_rallies(folder, stroke_table(raw, class_map))
    urls, listed = pd.read_csv(csv).set_index("video").url, []
    for match_id, part in rows.groupby("match_id"):
        m = next(matches[matches.match_id == match_id].itertuples())
        starts = rally_windows(raw[raw.match_id == match_id]).set_index(["set_id", "rally"]).start_s
        data = build_match(m, urls[match_id], starts, folder, [named[i] for i in part.index], part, strokes, rallies, hit_params, net)
        path = a.out / f"{slug(m)}.json"
        path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8", newline="\n")
        listed.append({"id": path.stem, "match_id": match_id, "date": m.date})
        print(f"{path.stem}: {len(data['rallies'])} rallies of {data['points']} points, {path.stat().st_size / 1e3:.0f} KB, {data['check']}", flush=True)
    return listed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", type=Path, nargs="+", required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "pipeline.yaml")
    ap.add_argument("--data", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "dashboard" / "static" / "matches")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(2, len(a.tables))) as pool:  # two at a time fit a small laptop's memory
        listed = [line for part in pool.map(build_folder, a.tables, [a] * len(a.tables)) for line in part]
    listed.sort(key=lambda x: (x["date"], x["id"]), reverse=True)
    (a.out / "matches.json").write_text(json.dumps(listed, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
