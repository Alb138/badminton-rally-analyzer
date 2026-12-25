import math

import numpy as np
import pandas as pd

from badminton_analyzer.analytics.resample import (
    N_DRAWS, by_match, estimate, estimate_gap, match_weights, paired_mean, ratio, ratio_diff,
)


def test_weights_resample_whole_matches():
    w = match_weights(5, n_draws=300, seed=1)
    assert w.shape == (300, 5)
    assert (w.sum(axis=1) == 5).all()
    assert (w >= 0).all()
    assert np.array_equal(w, match_weights(5, n_draws=300, seed=1))
    assert match_weights(5).shape == (N_DRAWS, 5)


def test_value_is_a_ratio_of_totals_not_a_mean_of_ratios():
    e = estimate(ratio(np.array([1.0, 1.0]), np.array([2.0, 8.0])), 2)
    assert e.value == 0.2


def test_identical_matches_give_a_zero_width_interval():
    e = estimate(ratio(np.full(6, 3.0), np.full(6, 10.0)), 6)
    assert (e.value, e.low, e.high) == (0.3, 0.3, 0.3)


def test_interval_widens_when_matches_disagree():
    e = estimate(ratio(np.array([0.0, 10.0]), np.array([10.0, 10.0])), 2)
    assert e.value == 0.5
    assert e.low < 0.5 < e.high


def test_differences_and_paired_means_resample_the_same_matches():
    d = estimate(ratio_diff(np.array([5.0, 5.0]), np.array([10.0, 10.0]), np.array([2.0, 2.0]), np.array([10.0, 10.0])), 2)
    assert (d.value, d.low, d.high) == (0.3, 0.3, 0.3)
    p = estimate(paired_mean(np.array([0.1, 0.3])), 2)
    assert math.isclose(p.value, 0.2)
    assert p.low < 0.2 < p.high


def test_empty_denominator_gives_nan_not_an_error():
    e = estimate(ratio(np.array([0.0, 0.0]), np.array([0.0, 0.0])), 2)
    assert math.isnan(e.value) and math.isnan(e.low) and math.isnan(e.high)
    none = estimate(ratio(np.array([]), np.array([])), 0)
    assert math.isnan(none.value) and math.isnan(none.low)


def test_gap_between_two_sets_of_matches_resamples_each_separately():
    same = estimate_gap(ratio(np.full(3, 4.0), np.full(3, 10.0)), 3, ratio(np.full(5, 1.0), np.full(5, 10.0)), 5)
    assert np.allclose([same.value, same.low, same.high], 0.3)
    varied = ratio(np.array([0.0, 10.0]), np.array([10.0, 10.0]))
    gap = estimate_gap(varied, 2, varied, 2)
    assert gap.value == 0.0 and gap.low < 0 < gap.high  # the same draws on both sides would give zero width
    assert math.isnan(estimate_gap(varied, 2, ratio(np.array([]), np.array([])), 0).value)


def test_by_match_aligns_and_fills_missing_matches_with_zero():
    values = pd.Series([1.0, 2.0, 4.0])
    match = pd.Series(["B", "A", "B"])
    assert by_match(values, match, ["A", "B", "C"]).tolist() == [2.0, 5.0, 0.0]
