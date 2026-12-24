"""Questions 1-4: how rallies end, which shots carry risk and reward, the serve, and pressure.

Every function reports men's and women's singles separately, and every interval resamples the
matches of the event it describes.
"""
import numpy as np
import pandas as pd

from badminton_analyzer.analytics.resample import Estimate, by_match, estimate, ratio, ratio_diff
from badminton_analyzer.analytics.tables import ENDINGS, ERRORS, EVENTS, RALLY_KEYS, UNKNOWN
from badminton_analyzer.data.shuttleset import MERGED_CLASSES

LENGTH_BINS = (("1-3", 1, 3), ("4-6", 4, 6), ("7-12", 7, 12), ("13+", 13, None))
SERVE_KINDS = ("short", "long", UNKNOWN)
PRESSURE_MIN_SCORE = 17
PRESSURE_MAX_GAP = 2


def _events(df: pd.DataFrame):
    for event in EVENTS:
        part = df[df.event == event]
        if len(part):
            yield event, part, sorted(part.match_id.unique())


def _share(df: pd.DataFrame, hit: pd.Series, of: pd.Series, ids: list[str]) -> Estimate:
    """Resampled share: rows where `hit` among rows where `of`, both summed per match."""
    num = by_match((hit & of).astype(float), df.match_id, ids)
    den = by_match(of.astype(float), df.match_id, ids)
    return estimate(ratio(num, den), len(ids))


def _known(rallies: pd.DataFrame) -> pd.DataFrame:
    return rallies[rallies.ending != UNKNOWN]


def rally_endings(rallies: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for event, part, ids in _events(rallies):
        known = _known(part)
        everything = pd.Series(True, index=known.index)
        for ending in ENDINGS:
            e = _share(known, known.ending == ending, everything, ids)
            rows.append({"event": event, "ending": ending, "share": e.value, "low": e.low, "high": e.high,
                         "rallies": len(known)})
    return pd.DataFrame(rows)


def ending_by_shot(rallies: pd.DataFrame) -> pd.DataFrame:
    known = _known(rallies)
    known = known[known.last_shot != UNKNOWN]
    rows = []
    for event, part, _ in _events(known):
        for shot in MERGED_CLASSES:
            s = part[part.last_shot == shot]
            if len(s):
                rows.append({"event": event, "last_shot": shot, "winner": int((s.ending == "winner").sum()),
                             "error": int(s.ending.isin(ERRORS).sum()), "other": int((s.ending == "other").sum()),
                             "rallies": len(s)})
    return pd.DataFrame(rows)


def shot_risk_reward(strokes: pd.DataFrame, rallies: pd.DataFrame) -> pd.DataFrame:
    """Per shot type: the share that win the rally outright, and the share that lose it by the hitter's error."""
    known = _known(rallies)[[*RALLY_KEYS, "ending"]]
    s = strokes.merge(known, on=RALLY_KEYS, how="inner")
    s = s[s.shot != UNKNOWN]
    win = s["last"] & (s.ending == "winner")
    err = s["last"] & s.ending.isin(ERRORS)
    rows = []
    for event, part, ids in _events(s):
        for shot in MERGED_CLASSES:
            is_shot = part.shot == shot
            if not is_shot.any():
                continue
            w = _share(part, win.loc[part.index], is_shot, ids)
            e = _share(part, err.loc[part.index], is_shot, ids)
            rows.append({"event": event, "shot": shot, "strokes": int(is_shot.sum()),
                         "win": w.value, "win_low": w.low, "win_high": w.high,
                         "err": e.value, "err_low": e.low, "err_high": e.high})
    return pd.DataFrame(rows)


def _in_bin(length: pd.Series, low: int, high: int | None) -> pd.Series:
    return (length >= low) & (length <= high) if high is not None else length >= low


def serve_advantage(rallies: pd.DataFrame) -> pd.DataFrame:
    """The server's rally win rate, overall and by rally length in strokes."""
    r = rallies[rallies.winner.notna()]
    server_won = r.server == r.winner
    rows = []
    for event, part, ids in _events(r):
        groups = [("all", pd.Series(True, index=part.index))]
        groups += [(label, _in_bin(part.length, lo, hi)) for label, lo, hi in LENGTH_BINS]
        for label, mask in groups:
            e = _share(part, server_won.loc[part.index], mask, ids)
            rows.append({"event": event, "length": label, "server_win": e.value, "low": e.low, "high": e.high,
                         "rallies": int(mask.sum())})
    return pd.DataFrame(rows)


def serve_kinds(rallies: pd.DataFrame) -> pd.DataFrame:
    """How often each serve is used, and the server's win rate after it."""
    r = rallies[rallies.winner.notna()]
    server_won = r.server == r.winner
    rows = []
    for event, part, ids in _events(r):
        for kind in SERVE_KINDS:
            mask = part.serve_kind == kind
            e = _share(part, server_won.loc[part.index], mask, ids)
            rows.append({"event": event, "serve_kind": kind, "share": float(mask.mean()), "server_win": e.value,
                         "low": e.low, "high": e.high, "rallies": int(mask.sum())})
    return pd.DataFrame(rows)


def is_late_close(rallies: pd.DataFrame) -> pd.Series:
    a, b = rallies.score_a_before, rallies.score_b_before
    return (np.minimum(a, b) >= PRESSURE_MIN_SCORE) & ((a - b).abs() <= PRESSURE_MAX_GAP)


def _late_vs_other(part: pd.DataFrame, value: pd.Series, late: pd.Series, ids: list[str]) -> Estimate:
    m = part.match_id
    return estimate(ratio_diff(by_match(value * late, m, ids), by_match(late.astype(float), m, ids),
                               by_match(value * ~late, m, ids), by_match((~late).astype(float), m, ids)), len(ids))


def pressure(rallies: pd.DataFrame) -> pd.DataFrame:
    """Late close points (both on 17 or more, at most 2 apart, before the rally) against all other points."""
    rows = []
    for event, part, ids in _events(rallies):
        known = _known(part)
        measures = (("error_share", known, known.ending.isin(ERRORS).astype(float)),
                    ("mean_length", part, part.length.astype(float)))
        for measure, df, value in measures:
            late = is_late_close(df)
            d = _late_vs_other(df, value, late, ids)
            rows.append({"event": event, "measure": measure, "late_close": float(value[late].mean()),
                         "other": float(value[~late].mean()), "diff": d.value, "low": d.low, "high": d.high,
                         "late_close_rallies": int(late.sum()), "other_rallies": int((~late).sum())})
    return pd.DataFrame(rows)
