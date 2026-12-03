"""Shared helpers for benchmark runners: environment capture and statistics."""

from __future__ import annotations

import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

from customer_support_inference.backends.mlx_backend import MLXBackend


def _sh(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return None


def _git(root: Path, *args: str) -> str | None:
    """stdout of a git command, or None if git is missing or the command fails."""
    try:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def git_state(root: Path) -> tuple[str | None, bool | None]:
    """Return (short commit, dirty) for the repository at `root`.

    dirty is None when the state cannot be determined: such a run must not be
    treated as a reference run. Untracked files (e.g. new run directories) are
    ignored.
    """
    commit = _git(root, "rev-parse", "--short", "HEAD")
    status = _git(root, "status", "--porcelain", "--untracked-files=no")
    if commit is None or status is None:
        return commit, None
    return commit, bool(status)


def capture_env(backend: MLXBackend) -> dict:
    root = Path(__file__).resolve().parents[3]
    git_commit, git_dirty = git_state(root)
    return {
        "chip": _sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "memory_gb": int(_sh(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30,
        "perf_cores": _sh(["sysctl", "-n", "hw.perflevel0.physicalcpu"]),
        "eff_cores": _sh(["sysctl", "-n", "hw.perflevel1.physicalcpu"]),
        "macos": platform.mac_ver()[0],
        "python": sys.version.split()[0],
        "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"),
        "model_id": backend.model_id,
        "model_revision": backend.model_revision(),
        "model_load_s": backend.load_time_s,
        "power_source": (_sh(["pmset", "-g", "batt"]) or "").split("\n")[0],
        "low_power_mode": _sh(["sh", "-c", "pmset -g | grep -i lowpowermode"]),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


def describe(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    mean = float(a.mean())
    std = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    median = float(np.median(a))
    mad = float(np.median(np.abs(a - median)))
    # Robust outliers: > 3 scaled MADs from the median.
    threshold = 3 * 1.4826 * mad
    outliers = int(np.sum(np.abs(a - median) > threshold)) if mad > 0 else 0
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
        "mad": mad,
        "outliers_3mad": outliers,
    }
