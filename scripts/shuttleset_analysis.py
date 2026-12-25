"""Write docs/results/shuttleset_analysis.md and its charts from ShuttleSet's labels.

Usage: uv run python scripts/shuttleset_analysis.py [--data configs/data.yaml]
       [--players configs/shuttleset_players.yaml] [--out docs/results/shuttleset_analysis.md]
       [--charts docs/results/shuttleset_analysis]

Only the text between the results markers is replaced; the written conclusions around it are kept.
"""
import argparse
import math
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from badminton_analyzer.analytics import charts
from badminton_analyzer.analytics import players as pl
from badminton_analyzer.analytics import questions as q
from badminton_analyzer.analytics.resample import N_DRAWS
from badminton_analyzer.analytics.tables import (
    ENDINGS, EVENTS, build_rallies, build_strokes, load_events, unlabelled_points,
)
from badminton_analyzer.data.shuttleset import MERGED_CLASSES, load_shot_class_map, load_shuttleset_strokes
from badminton_analyzer.tracking.report import write_results

ROOT = Path(__file__).resolve().parents[1]
SHUTTLESET_COMMIT = "fa30834"
PROFILE = ("Viktor AXELSEN", "CHOU Tien Chen")
CHART_FILES = {"endings": "endings.png", "risk_reward": "risk_reward.png", "serve": "serve.png",
               "margin": "margin.png", "shot_mix": "shot_mix.png", "landings": "landings.png"}
EVENT_NAMES = charts.EVENT_NAMES
TEMPLATE = "# How professional singles is won: ShuttleSet's labels\n\n<!-- results:start -->\n<!-- results:end -->\n"


def analyse(strokes: pd.DataFrame, rallies: pd.DataFrame, matches: pd.DataFrame) -> dict:
    shared = pl.shared_opponents(matches, *PROFILE)
    margin, margin_stats = pl.margin_split(rallies)
    return {
        "strokes": strokes, "rallies": rallies, "matches": matches, "shared": shared,
        "unlabelled": unlabelled_points(strokes, rallies).set_index("event"),
        "endings": q.rally_endings(rallies), "ending_by_shot": q.ending_by_shot(rallies),
        "risk_reward": q.shot_risk_reward(strokes, rallies), "serve": q.serve_advantage(rallies),
        "serve_parity": q.serve_parity(rallies), "serve_kinds": q.serve_kinds(rallies),
        "pressure": q.pressure(rallies),
        "margin": margin, "margin_stats": margin_stats, "final_margins": pl.final_margins(strokes),
        "style": pl.style_gaps(strokes),
        "shot_mix": pl.shot_mix(strokes, PROFILE), "shot_mix_shared": pl.shot_mix(strokes, PROFILE, shared),
        "sources": pl.point_sources(rallies, PROFILE), "sources_shared": pl.point_sources(rallies, PROFILE, shared),
        "zones": pl.landing_zones(strokes, PROFILE), "zones_shared": pl.landing_zones(strokes, PROFILE, shared),
        "gaps": {"shot": pl.profile_gaps("shot", strokes, PROFILE),
                 "source": pl.profile_gaps("source", rallies, PROFILE),
                 "zone": pl.profile_gaps("zone", strokes, PROFILE)},
        "landings": {p: pl.landings(strokes, p) for p in PROFILE},
    }


def draw(results: dict, folder: Path) -> None:
    charts.plot_endings(results["endings"], folder / CHART_FILES["endings"])
    charts.plot_risk_reward(results["risk_reward"], folder / CHART_FILES["risk_reward"])
    charts.plot_serve_advantage(results["serve"], folder / CHART_FILES["serve"])
    charts.plot_margin(results["margin"], folder / CHART_FILES["margin"])
    charts.plot_shot_mix(results["shot_mix"], folder / CHART_FILES["shot_mix"])
    charts.plot_landings(results["landings"], folder / CHART_FILES["landings"])


def pct(x: float) -> str:
    return "–" if x is None or math.isnan(x) else f"{x * 100:.1f}%"


def ci(value: float, low: float, high: float) -> str:
    if math.isnan(value):
        return "–"
    if math.isnan(low):
        return pct(value)
    return f"{pct(value)} [{low * 100:.1f}, {high * 100:.1f}]"


def points(value: float, low: float, high: float) -> str:
    """A difference of two shares, in percentage points."""
    if math.isnan(value):
        return "–"
    return f"{value * 100:+.1f} pp [{low * 100:+.1f}, {high * 100:+.1f}]"


def num(value: float, low: float, high: float, unit: str) -> str:
    if math.isnan(value):
        return "–"
    return f"{value:+.1f} {unit} [{low:+.1f}, {high:+.1f}]"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _events(df: pd.DataFrame) -> list[str]:
    return [e for e in EVENTS if e in set(df.event)]


def code_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _data(r: dict, dropped_duplicates: int) -> str:
    s, ra = r["strokes"], r["rallies"]
    events = _events(ra)
    rows = [["Matches", *[s[s.event == e].match_id.nunique() for e in events]],
            ["Rallies", *[f"{(ra.event == e).sum():,}" for e in events]],
            ["Strokes", *[f"{(s.event == e).sum():,}" for e in events]],
            ["Players", *[s[s.event == e].hitter.nunique() for e in events]],
            ["Points in the final set scores", *[f"{r['unlabelled'].loc[e, 'points']:,}" for e in events]],
            ["Points with no labelled rally", *[_share_of(r["unlabelled"].loc[e]) for e in events]]]
    issues = ra.ending_issue.value_counts()
    serve_only = int((~ra.complete & (ra.length == 1)).sum())
    note = (f"Rallies left out of the questions on how rallies end: {int(issues.get('missing', 0))} with no "
            f"recorded ending, and {int(issues.get('conflict', 0))} whose recorded ending contradicts who won the "
            f"point. Of the {int(issues.get('missing', 0))}, {serve_only} hold only the serve, so their labels "
            f"probably stop early: rallies with no recorded ending are also left out wherever rally length or the "
            f"kind of serve matters. Strokes ShuttleSet couldn't type ({int((s.shot == 'unknown').sum())}, serves aside) are left "
            f"out of the shot-type breakdowns; every rally's first stroke counts as a serve.")
    if dropped_duplicates:
        note += f" Stroke rows listed twice in ShuttleSet were counted once ({dropped_duplicates})."
    return "### Data\n\n" + table(["", *[EVENT_NAMES[e] for e in events]], rows) + "\n\n" + note


def _share_of(row: pd.Series) -> str:
    return f"{row.unlabelled:,} ({row.unlabelled / row.points:.1%})" if row.points else "–"


def _q1(r: dict, img: str) -> str:
    e = r["endings"]
    events = _events(e)
    rows = [[charts.ENDING_NAMES[k], *[ci(*e[(e.event == ev) & (e.ending == k)][["share", "low", "high"]].iloc[0])
                                       for ev in events]] for k in ENDINGS]
    rows.append(["Rallies", *[f"{int(e[e.event == ev].rallies.iloc[0]):,}" for ev in events]])
    shots = r["ending_by_shot"]
    by_shot = [[charts.SHOT_NAMES[k], *[_ending_counts(shots, ev, k) for ev in events]] for k in MERGED_CLASSES]
    return ("### 1. How do rallies end?\n\n" + f"![How rallies end]({img})\n\n"
            + table(["Ending", *[EVENT_NAMES[ev] for ev in events]], rows)
            + "\n\nThe last shot of each rally, as winners / errors / other:\n\n"
            + table(["Last shot", *[EVENT_NAMES[ev] for ev in events]], by_shot))


def _ending_counts(shots: pd.DataFrame, event: str, shot: str) -> str:
    row = shots[(shots.event == event) & (shots.last_shot == shot)]
    if row.empty:
        return "–"
    row = row.iloc[0]
    return f"{row.winner} / {row.error} / {row.other}"


def _q2(r: dict, img: str) -> str:
    d = r["risk_reward"]
    events = _events(d)
    header = ["Shot"]
    for ev in events:
        header += [f"{ev} shots", f"{ev} won outright", f"{ev} lost by error", f"{ev} won minus lost"]
    rows = []
    for shot in MERGED_CLASSES:
        row = [charts.SHOT_NAMES[shot]]
        for ev in events:
            x = d[(d.event == ev) & (d.shot == shot)]
            if x.empty:
                row += ["–"] * 4
                continue
            x = x.iloc[0]
            row += [f"{int(x.strokes):,}", ci(x.win, x.win_low, x.win_high), ci(x.err, x.err_low, x.err_high),
                    points(x.net, x.net_low, x.net_high)]
        rows.append(row)
    return ("### 2. Which shots carry the most risk and reward?\n\n" + f"![Risk and reward by shot type]({img})\n\n"
            + "Of all shots of each type, the share that won the rally outright and the share that lost it by the "
              "hitter's own error (out, into the net, or short of it).\n\n" + table(header, rows))


def _q3(r: dict, img: str) -> str:
    d, k = r["serve"], r["serve_kinds"]
    events = _events(d)
    lengths = list(dict.fromkeys(d.length))
    rows = [[length, *[_serve_cell(d[(d.event == ev) & (d.length == length)]) for ev in events]] for length in lengths]
    kinds = []
    for kind in q.SERVE_KINDS:
        row = [kind]
        for ev in events:
            x = k[(k.event == ev) & (k.serve_kind == kind)].iloc[0]
            row += [pct(x.share), ci(x.server_win, x.low, x.high)]
        kinds.append(row)
    kind_header = ["Serve", *[c for ev in events for c in (f"{ev} share of serves", f"{ev} server won")]]
    return ("### 3. Does serving help?\n\n" + f"![Server's win rate by rally length]({img})\n\n"
            + "Rallies won by the server, by rally length in strokes (rallies in brackets):\n\n"
            + table(["Rally length", *[EVENT_NAMES[ev] for ev in events]], rows)
            + "\n\n" + _parity_note(r["serve_parity"], events)
            + "\n\nBy the kind of serve (\"unknown\": ShuttleSet didn't label it short or long):\n\n"
            + table(kind_header, kinds))


def _parity_note(d: pd.DataFrame, events: list[str]) -> str:
    rows = [[f"{length} number of strokes",
             *[_serve_cell(d[(d.event == ev) & (d.length == length)]) for ev in events]] for length in ("odd", "even")]
    return ("Rally length has a built-in effect: the server hits every odd-numbered stroke, and most rallies end in "
            "the last hitter's error, so the server tends to lose rallies of odd length and win those of even "
            "length. Each group above therefore covers as many odd lengths as even ones.\n\n"
            + table(["Rallies with an", *[EVENT_NAMES[ev] for ev in events]], rows))


def _serve_cell(x: pd.DataFrame) -> str:
    x = x.iloc[0]
    return f"{ci(x.server_win, x.low, x.high)} ({int(x.rallies):,})"


def _q4(r: dict) -> str:
    d = r["pressure"]
    rows = []
    for x in d.itertuples():
        if x.measure == "error_share":
            name, cells = "Rallies ending in an error", (pct(x.late_close), pct(x.other), points(x.diff, x.low, x.high))
        else:
            name = "Rally length (strokes)"
            cells = (f"{x.late_close:.1f}" if not math.isnan(x.late_close) else "–", f"{x.other:.1f}",
                     num(x.diff, x.low, x.high, "strokes"))
        rows.append([EVENT_NAMES[x.event], name, *cells, f"{x.late_close_rallies:,} / {x.other_rallies:,}",
                     x.late_close_matches])
    return ("### 4. Do errors rise under pressure?\n\n"
            + f"Late and close points: before the rally, both players have {q.PRESSURE_MIN_SCORE} or more and are at "
              f"most {q.PRESSURE_MAX_GAP} apart.\n\n"
            + table(["Event", "Measure", "Late and close", "Other points", "Difference [95%]",
                     "Rallies (late and close / other)", "Matches with a late and close rally"], rows))


def _q5(r: dict, img: str) -> str:
    m, stats, style = r["margin"], r["margin_stats"], r["style"]
    if m.empty:
        return "### 5. How do match winners win?\n\nNo men's singles matches."
    final = r["final_margins"].loc[m.match_id].to_numpy()
    n = len(m)
    facts = [["Match winner's margin per match, in these rallies", f"{m.margin.mean():.1f}"],
             ["… from hitting more winners", _mean_ci(stats["winners_gap"])],
             ["… from the loser making more errors", _mean_ci(stats["errors_gap"])],
             ["Share of the margin from errors", ci(*_parts(stats["share"]))],
             ["Share of all these rallies ending in an error", ci(*_parts(stats["baseline"]))],
             ["Difference between those two shares", points(*_parts(stats["excess"]))],
             ["Matches where the loser hit more winners", f"{int((m.from_winners < 0).sum())} of {n}"],
             ["Matches where the winner made more errors", f"{int((m.from_errors < 0).sum())} of {n}"]]
    names = {"smash_share": "Smashes, share of shots", "net_share": "Net shots, share of shots",
             "backhand_share": "Backhands, share of shots"}
    rows = [[names[x.measure], pct(x.winner), pct(x.loser), points(x.diff, x.low, x.high)] for x in style.itertuples()]
    return ("### 5. How do match winners win? (men's singles)\n\n" + f"![Each match's margin, split]({img})\n\n"
            + f"Counting rallies with a recorded winner or error, over {n} matches:\n\n"
            + table(["", "Men's singles"], facts) + "\n\n"
            + f"In the final set scores, winners won by {final.mean():.1f} points per match on average. The margin "
              f"here differs from the final score in {int((final != m.margin.to_numpy()).sum())} of {n} matches, "
              f"because rallies with no recorded ending, a contradictory one or an \"other\" ending are left out, "
              f"and some points have no labelled rally.\n\n"
            + "Style, match winner against match loser (difference: the mean of each match's difference). Serves are "
              "left out: the winner of a rally serves next, so match winners serve more.\n\n"
            + table(["Measure", "Match winners", "Match losers", "Difference [95%]"], rows))


def _parts(e) -> tuple[float, float, float]:
    return e.value, e.low, e.high


def _mean_ci(e) -> str:
    return f"{e.value:+.1f} [{e.low:+.1f}, {e.high:+.1f}]"


ZONE_NAMES = {"long": "past the back line", "back": "the last 1.5 m of the court", "middle": "the middle",
              "front": "in front of the short service line", "own side": "their own side of the net"}


def _record(matches: pd.DataFrame, player: str, opponents=None) -> str:
    m = matches[(matches.winner == player) | (matches.loser == player)]
    if opponents is not None:
        m = m[m.winner.isin(opponents) | m.loser.isin(opponents)]
    return f"{len(m)} matches, won {int((m.winner == player).sum())}"


def _q6(r: dict, shot_img: str, land_img: str) -> str:
    shared, matches = r["shared"], r["matches"]
    cols = [(p, False) for p in PROFILE] + [(p, True) for p in PROFILE]
    header = ["", *[f"{p}{' (vs shared opponents)' if s else ''}" for p, s in cols]]

    def cell(df, key, value, player):
        x = df[(df.player == player) & (df[key] == value)]
        return "–" if x.empty else ci(*x[["share", "low", "high"]].iloc[0])

    def gap(kind, value):
        g = r["gaps"][kind]
        return points(*g[g[kind] == value][["diff", "low", "high"]].iloc[0])

    def rows(kind, name, values, label):
        return [[label(v), *[cell(r[f"{name}_shared" if sh else name], kind, v, p) for p, sh in cols], gap(kind, v)]
                for v in values]

    split = [*header, "Axelsen minus Chou (all matches)"]
    mix = rows("shot", "shot_mix", pl.RALLY_SHOTS, charts.SHOT_NAMES.get)
    src = rows("source", "sources", pl.POINT_SOURCES, str)
    zones = rows("zone", "zones", pl.LANDING_ZONES, ZONE_NAMES.get)
    records = [_record(matches, p, shared if sh else None) for p, sh in cols]
    return ("### 6. Viktor Axelsen and Chou Tien Chen\n\n"
            + f"Shared opponents: {', '.join(shared) if shared else 'none'}.\n\n"
            + table(header, [["Matches", *records]]) + "\n\n"
            + f"![Shot mix]({shot_img})\n\n" + "Shots after the serve:\n\n"
            + table(["Shot", *split[1:]], mix) + "\n\n"
            + "How their rallies end (rallies with a recorded winner or error):\n\n"
            + table(split, src) + "\n\n"
            + f"![Where their shots land]({land_img})\n\n"
            + "Landing maps: every shot but the serve, drawn from the hitter's side, so the opponent's back boundary "
              "is at the top and the net at the bottom. The same landings by zone:\n\n"
            + table(["Landing in", *split[1:]], zones)
            + f"\n\nAgainst shared opponents only, no share of Axelsen's in these three tables moves by more than "
              f"{_largest_shift(r, PROFILE[0])}.")


def _largest_shift(r: dict, player: str) -> str:
    shifts = []
    for name, kind in (("shot_mix", "shot"), ("sources", "source"), ("zones", "zone")):
        every, shared = (r[k][r[k].player == player].set_index(kind).share for k in (name, f"{name}_shared"))
        shifts.append((every - shared).abs().max())
    return "–" if all(pd.isna(x) for x in shifts) else f"{max(x for x in shifts if pd.notna(x)) * 100:.1f} pp"


def render(results: dict, charts_rel: str, dropped_duplicates: int = 0) -> str:
    img = {k: f"{charts_rel}/{v}" for k, v in CHART_FILES.items()}
    provenance = (f"_Generated by `scripts/shuttleset_analysis.py` from ShuttleSet's labels (commit "
                  f"`{SHUTTLESET_COMMIT}`) at code commit `{code_commit()}` on {date.today().isoformat()}. "
                  f"Intervals are 95%, from {N_DRAWS:,} resamples of whole matches._")
    parts = [provenance, _data(results, dropped_duplicates), _q1(results, img["endings"]),
             _q2(results, img["risk_reward"]), _q3(results, img["serve"]), _q4(results),
             _q5(results, img["margin"]), _q6(results, img["shot_mix"], img["landings"])]
    return "\n\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--players", type=Path, default=ROOT / "configs" / "shuttleset_players.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "shuttleset_analysis.md")
    ap.add_argument("--charts", type=Path, default=ROOT / "docs" / "results" / "shuttleset_analysis")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(a.data.read_text(encoding="utf-8"))["shuttleset"]
    resolve = lambda p: Path(p) if Path(p).is_absolute() else ROOT / p  # noqa: E731
    match_csv = resolve(cfg["match_csv"])
    raw = load_shuttleset_strokes(resolve(cfg["root"]))
    matches = pd.read_csv(match_csv)
    strokes = build_strokes(raw, matches, pd.read_csv(match_csv.parent / "homography.csv"),
                            load_shot_class_map(resolve(cfg["class_map"])), load_events(a.players))
    rallies = build_rallies(strokes)

    results = analyse(strokes, rallies, matches)
    draw(results, a.charts)
    charts_rel = Path(os.path.relpath(a.charts.resolve(), a.out.resolve().parent)).as_posix()
    write_results(a.out, render(results, charts_rel, len(raw) - len(strokes)), template=TEMPLATE)
    print(f"wrote {a.out} and {len(CHART_FILES)} charts in {a.charts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
