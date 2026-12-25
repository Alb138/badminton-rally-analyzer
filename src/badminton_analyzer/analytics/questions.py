"""Questions 1-4: how rallies end, which shots carry risk and reward, the serve, and pressure.

Every function reports men's and women's singles separately, and every interval resamples the
matches of the event it describes.
"""
import numpy as np
import pandas as pd

from badminton_analyzer.analytics.resample import Estimate, by_match, estimate, ratio, ratio_diff
from badminton_analyzer.analytics.tables import ENDINGS, ERRORS, EVENTS, RALLY_KEYS, UNKNOWN
from badminton_analyzer.data.shuttleset import MERGED_CLASSES

# Each bin holds as many odd as even lengths: the server hits every odd stroke and most rallies end in the last
# hitter's error, so the server wins far fewer odd-length rallies than even-length ones.
LENGTH_BINS = (("1-4", 1, 4), ("5-8", 5, 8), ("9-12", 9, 12), ("13+", 13, None))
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
    """Per shot type: the share winning the rally outright, the share losing it by the hitter's error, and the gap."""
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
            gap = (win.loc[part.index] & is_shot).astype(float) - (err.loc[part.index] & is_shot).astype(float)
            n = estimate(ratio(by_match(gap, part.match_id, ids),
                               by_match(is_shot.astype(float), part.match_id, ids)), len(ids))
            rows.append({"event": event, "shot": shot, "strokes": int(is_shot.sum()),
                         "win": w.value, "win_low": w.low, "win_high": w.high,
                         "err": e.value, "err_low": e.low, "err_high": e.high,
                         "net": n.value, "net_low": n.low, "net_high": n.high})
    return pd.DataFrame(rows)


def _in_bin(length: pd.Series, low: int, high: int | None) -> pd.Series:
    return (length >= low) & (length <= high) if high is not None else length >= low


def _server_wins(rallies: pd.DataFrame, groups) -> pd.DataFrame:
    """The server's win rate per event in each group; `groups(part)` gives (label, mask) pairs."""
    r = rallies[rallies.winner.notna()]
    server_won = r.server == r.winner
    rows = []
    for event, part, ids in _events(r):
        for label, mask in groups(part):
            e = _share(part, server_won.loc[part.index], mask, ids)
            rows.append({"event": event, "length": label, "server_win": e.value, "low": e.low, "high": e.high,
                         "rallies": int(mask.sum())})
    return pd.DataFrame(rows)


def serve_advantage(rallies: pd.DataFrame) -> pd.DataFrame:
    """The server's rally win rate, overall and by rally length in strokes (rallies with a recorded ending)."""
    return _server_wins(rallies, lambda part: [
        ("all", pd.Series(True, index=part.index)),
        *((label, _in_bin(part.length, lo, hi) & part.complete) for label, lo, hi in LENGTH_BINS)])


def serve_parity(rallies: pd.DataFrame) -> pd.DataFrame:
    """The server's win rate in rallies of odd and even length: why length bins must hold as many of each."""
    odd = rallies.length % 2 == 1
    return _server_wins(rallies, lambda part: [("odd", odd.loc[part.index] & part.complete),
                                               ("even", ~odd.loc[part.index] & part.complete)])


def serve_kinds(rallies: pd.DataFrame) -> pd.DataFrame:
    """How often each serve is used, and the server's win rate after it (rallies with a recorded ending)."""
    r = rallies[rallies.winner.notna() & rallies.complete]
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
        known, complete = _known(part), part[part.complete]
        measures = (("error_share", known, known.ending.isin(ERRORS).astype(float)),
                    ("mean_length", complete, complete.length.astype(float)))
        for measure, df, value in measures:
            late = is_late_close(df)
            d = _late_vs_other(df, value, late, ids)
            rows.append({"event": event, "measure": measure, "late_close": float(value[late].mean()),
                         "other": float(value[~late].mean()), "diff": d.value, "low": d.low, "high": d.high,
                         "late_close_rallies": int(late.sum()), "other_rallies": int((~late).sum()),
                         "late_close_matches": int(df.match_id[late].nunique())})
    return pd.DataFrame(rows)
