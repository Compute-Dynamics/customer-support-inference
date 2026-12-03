"""Statistics shared by runners, figure scripts and the explorer notebook.

numpy only: runners must not depend on pandas (a dev dependency). Callers
holding a pandas Series pass `series.to_numpy()` and wrap the result.
"""

from __future__ import annotations

import numpy as np

MAD_SCALE = 1.4826  # makes the MAD a consistent estimator of the std for normal data


def mad_outliers(values, k: float = 3.0) -> np.ndarray:
    """Boolean mask of values more than k scaled MADs from the median.

    When the MAD is 0 (more than half the values identical) the threshold is
    undefined and no value is flagged. Always returns a bool array.
    """
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return np.zeros(0, dtype=bool)
    median = np.median(a)
    mad = np.median(np.abs(a - median))
    if mad == 0:
        return np.zeros(a.shape, dtype=bool)
    return np.abs(a - median) > k * MAD_SCALE * mad


def describe(values) -> dict:
    """Summary statistics written to summary.json (keys are part of the run format)."""
    a = np.asarray(values, dtype=float)
    mean = float(a.mean())
    std = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    median = float(np.median(a))
    return {
        "n": len(a),
        "mean": mean,
        "std": std,
        "cv_pct": 100 * std / mean if mean else None,
        "min": float(a.min()),
        "p50": median,
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
        "mad": float(np.median(np.abs(a - median))),
        "outliers_3mad": int(mad_outliers(a).sum()),
    }


def linear_fit(x, y, weights=None, n_boot: int = 2000, seed: int = 0) -> dict:
    """Weighted least-squares fit y = intercept + slope * x, with bootstrap 95 % CIs.

    `weights` multiply the residuals (numpy.polyfit convention, i.e. 1/sigma).
    Bootstrap resamples (x, y, w) triples with replacement using a seeded RNG,
    so results are reproducible. `n_boot_used` reports how many resamples were
    fittable.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=float)

    def ols(idx):
        slope, intercept = np.polyfit(x[idx], y[idx], 1, w=w[idx])
        return float(slope), float(intercept)

    slope, intercept = ols(np.arange(len(x)))
    resid = y - (intercept + slope * x)
    r2 = 1 - resid.var() / y.var()
    rng = np.random.default_rng(seed)
    # A resample with a single distinct x cannot determine a line (and an all-zero
    # x makes polyfit raise): skip it. The RNG sequence is unchanged, so fits with
    # no degenerate resample give exactly the same CIs as before.
    resamples = (rng.integers(0, len(x), len(x)) for _ in range(n_boot))
    boot = [ols(idx) for idx in resamples if np.unique(x[idx]).size >= 2]
    s_lo, s_hi = np.percentile([b[0] for b in boot], [2.5, 97.5])
    i_lo, i_hi = np.percentile([b[1] for b in boot], [2.5, 97.5])
    return {
        "slope": slope,
        "slope_ci95": [float(s_lo), float(s_hi)],
        "intercept": intercept,
        "intercept_ci95": [float(i_lo), float(i_hi)],
        "r2": float(r2),
        "n": len(x),
        "n_boot_used": len(boot),
    }
