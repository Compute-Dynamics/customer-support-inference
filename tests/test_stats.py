"""Shared statistics: behaviour, and exact agreement with published results."""

import json
from pathlib import Path

import numpy as np
import pytest

from customer_support_inference.core.stats import describe, linear_fit, mad_outliers

ROOT = Path(__file__).resolve().parents[1]
L1 = ROOT / "experiments" / "level-1-characterization"


# --- mad_outliers -----------------------------------------------------------


def test_constant_values_have_no_outliers_and_return_a_bool_mask():
    mask = mad_outliers([125.0] * 10)
    assert mask.dtype == bool
    assert not mask.any()


def test_majority_identical_values_flag_nothing():
    # MAD is 0 when more than half the values are identical.
    mask = mad_outliers([125.0] * 7 + [126.0, 140.0, 150.0])
    assert mask.dtype == bool
    assert not mask.any()


def test_flags_a_clear_outlier():
    mask = mad_outliers([125.0, 126.0, 124.0, 125.5, 124.5, 125.2, 200.0])
    assert mask.tolist() == [False] * 6 + [True]


def test_empty_input():
    assert mad_outliers([]).shape == (0,)


# --- describe ---------------------------------------------------------------


def test_describe_basic_values():
    d = describe([1.0, 2.0, 3.0, 4.0])
    assert d["n"] == 4
    assert d["mean"] == 2.5
    assert d["p50"] == 2.5
    assert d["min"] == 1.0 and d["max"] == 4.0
    assert d["std"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert d["outliers_3mad"] == 0


def test_describe_single_value_has_zero_std():
    d = describe([7.0])
    assert d["std"] == 0.0
    assert d["cv_pct"] == 0.0


# --- linear_fit -------------------------------------------------------------


def test_linear_fit_recovers_an_exact_line():
    x = np.arange(10.0)
    f = linear_fit(x, 3.0 + 2.0 * x, n_boot=50)
    assert f["slope"] == pytest.approx(2.0)
    assert f["intercept"] == pytest.approx(3.0)
    assert f["r2"] == pytest.approx(1.0)


def test_linear_fit_is_reproducible():
    rng = np.random.default_rng(1)
    x = np.repeat(np.arange(1.0, 6.0), 5)
    y = 1.0 + 0.5 * x + rng.normal(0, 0.1, x.size)
    assert linear_fit(x, y, n_boot=200) == linear_fit(x, y, n_boot=200)


# --- regression against published runs ------------------------------------------


def _rows(run_dir):
    return [json.loads(line) for line in (run_dir / "requests.jsonl").open()]


@pytest.mark.parametrize(
    "run_dir", sorted((L1 / "runtime-stability" / "runs").iterdir()), ids=lambda p: p.name
)
def test_describe_reproduces_runtime_stability_summaries(run_dir):
    summary = json.loads((run_dir / "summary.json").read_text())
    measured = [r for r in _rows(run_dir) if r["phase"] == "measured"]
    for metric, expected in summary["stats"].items():
        assert describe([r[metric] for r in measured]) == expected, metric


def test_linear_fit_reproduces_output_length_scaling_fits():
    run_dir = L1 / "output-length-scaling" / "runs" / "20261203-161420"
    summary = json.loads((run_dir / "summary.json").read_text())
    measured = [r for r in _rows(run_dir) if r["phase"] == "measured"]
    for engine, es in summary["engines"].items():
        rows = [r for r in measured if r["engine"] == engine]
        f = linear_fit(
            [r["n_target"] - 1 for r in rows],
            [r["decode_ms"] for r in rows],
            weights=[1.0 / r["n_target"] for r in rows],
        )
        expected = es["fit"]
        assert f["slope"] == expected["tpot_ms"]
        assert f["slope_ci95"] == expected["tpot_ci95"]
        assert f["intercept"] == expected["fixed_ms"]
        assert f["intercept_ci95"] == expected["fixed_ci95"]
        assert f["r2"] == expected["r2"]


def test_linear_fit_survives_degenerate_bootstrap_resamples():
    # With few points, some resamples contain a single distinct x and cannot be
    # fitted; an all-zero x (N = 1 in Output Length Scaling) makes polyfit raise.
    # Here ~32 % of resamples are all x = 0.
    x = [0.0, 0.0, 0.0, 7.0]
    y = [14.0, 14.5, 13.9, 147.0]
    f = linear_fit(x, y, n_boot=200)
    assert all(np.isfinite(f["slope_ci95"])) and all(np.isfinite(f["intercept_ci95"]))
    assert f["slope_ci95"][0] <= f["slope"] <= f["slope_ci95"][1]
