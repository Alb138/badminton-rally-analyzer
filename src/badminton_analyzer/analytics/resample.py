"""Uncertainty by resampling whole matches.

Rallies in one match share players and conditions, so they aren't independent draws. Each bootstrap draw
picks matches with replacement; a statistic is computed from per-match totals weighted by how often each
match was picked.
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

N_DRAWS = 2000
SEED = 0
LEVEL = 0.95
NAN = float("nan")

Stat = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float


def match_weights(n_matches: int, n_draws: int = N_DRAWS, seed: int = SEED) -> np.ndarray:
    """(n_draws, n_matches) counts: how many times each match is picked in each draw."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_matches, np.full(n_matches, 1 / n_matches), size=n_draws)


def estimate(stat: Stat, n_matches: int, n_draws: int = N_DRAWS, seed: int = SEED, level: float = LEVEL) -> Estimate:
    """The statistic on every match once, and its percentile interval over match resamples."""
    if n_matches == 0:
        return Estimate(NAN, NAN, NAN)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = float(stat(np.ones((1, n_matches)))[0])
        draws = stat(match_weights(n_matches, n_draws, seed))
    if np.isnan(draws).all():
        return Estimate(value, NAN, NAN)
    tail = (1 - level) / 2 * 100
    low, high = np.nanpercentile(draws, [tail, 100 - tail])
    return Estimate(value, float(low), float(high))


def estimate_gap(stat_a: Stat, n_a: int, stat_b: Stat, n_b: int, n_draws: int = N_DRAWS, seed: int = SEED,
                 level: float = LEVEL) -> Estimate:
    """a minus b for statistics resting on two separate sets of matches, each resampled on its own."""
    if n_a == 0 or n_b == 0:
        return Estimate(NAN, NAN, NAN)
    value = float(stat_a(np.ones((1, n_a)))[0] - stat_b(np.ones((1, n_b)))[0])
    draws = stat_a(match_weights(n_a, n_draws, seed)) - stat_b(match_weights(n_b, n_draws, seed + 1))
    if np.isnan(draws).all():
        return Estimate(value, NAN, NAN)
    tail = (1 - level) / 2 * 100
    low, high = np.nanpercentile(draws, [tail, 100 - tail])
    return Estimate(value, float(low), float(high))


def ratio(num: np.ndarray, den: np.ndarray) -> Stat:
    """Weighted total of `num` over weighted total of `den` (NaN when the denominator is 0)."""
    num, den = np.asarray(num, float), np.asarray(den, float)

    def stat(w: np.ndarray) -> np.ndarray:
        d = w @ den
        return np.where(d > 0, (w @ num) / np.where(d > 0, d, 1), np.nan)
    return stat


def ratio_diff(num1: np.ndarray, den1: np.ndarray, num2: np.ndarray, den2: np.ndarray) -> Stat:
    first, second = ratio(num1, den1), ratio(num2, den2)
    return lambda w: first(w) - second(w)


def paired_mean(values: np.ndarray) -> Stat:
    """Mean of one value per match (for example a winner-minus-loser difference)."""
    values = np.asarray(values, float)
    return lambda w: (w @ values) / w.sum(axis=1)


def by_match(values: pd.Series, match: pd.Series, match_ids: Sequence[str]) -> np.ndarray:
    """Per-match sums of `values`, in the order of `match_ids` (0 for a match with no rows)."""
    sums = pd.Series(np.asarray(values, float), index=np.asarray(match)).groupby(level=0).sum()
    return sums.reindex(list(match_ids), fill_value=0.0).to_numpy(float)
