"""mad_outliers must always return a boolean mask usable for filtering."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

from figures_baseline_a import mad_outliers  # noqa: E402


def test_constant_series_has_no_outliers_and_is_a_boolean_mask():
    s = pd.Series([125.0] * 10)
    mask = mad_outliers(s)
    assert mask.dtype == bool
    assert not mask.any()
    assert s[mask].empty  # usable as a filter


def test_majority_identical_values_does_not_crash():
    # MAD is 0 when more than half the values are identical.
    s = pd.Series([125.0] * 7 + [126.0, 140.0, 150.0])
    mask = mad_outliers(s)
    assert mask.dtype == bool
    assert len(s[mask]) == mask.sum()


def test_flags_a_clear_outlier():
    s = pd.Series([125.0, 126.0, 124.0, 125.5, 124.5, 125.2, 200.0])
    mask = mad_outliers(s)
    assert mask.dtype == bool
    assert mask.tolist() == [False] * 6 + [True]
