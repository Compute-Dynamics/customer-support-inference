"""Run loop shared by every experiment.

An experiment only describes *what* to run (a plan of requests and how to
execute one) and *how to summarize* it. This module handles the rest, the same
way for every experiment:

    runs/<timestamp>/config.json     experiment configuration (written first)
    runs/<timestamp>/env.json        hardware, software, model revision, git state
    runs/<timestamp>/requests.jsonl  one line per request, flushed as it completes
    runs/<timestamp>/summary.json    experiment-specific summary (written last)
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from customer_support_inference.backends.base import Backend
from customer_support_inference.benchmarks.common import capture_env


@dataclass(frozen=True)
class PlannedRequest:
    """One request of the plan. `params` are copied into its requests.jsonl line."""

    phase: str  # "warmup" (excluded from statistics) or "measured"
    params: dict = field(default_factory=dict)


def warmup_then_measured(warmup: int, measured: Iterable[dict], warmup_params: dict | None = None):
    """Plan: `warmup` requests with `warmup_params`, then one measured request per params dict."""
    plan = [PlannedRequest("warmup", {**(warmup_params or {}), "index": i}) for i in range(warmup)]
    return plan + [PlannedRequest("measured", p) for p in measured]


def interleaved_cells(cells: Sequence[dict], reps: int, seed: int) -> list[dict]:
    """All cells once per repetition, in a seeded random order within each repetition.

    Interleaving decorrelates slow drift (thermal, background load) from the
    experimental factors.
    """
    rng = random.Random(seed)
    out = []
    for rep in range(reps):
        order = list(cells)
        rng.shuffle(order)
        out += [{"rep": rep, **c} for c in order]
    return out


def new_run_dir(out: Path) -> Path:
    run_dir = Path(out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(path: Path, data) -> None:
    Path(path).write_text(json.dumps(data, indent=2))


def run_experiment(
    backend: Backend,
    config: dict,
    plan: Sequence[PlannedRequest],
    execute: Callable[[PlannedRequest], dict],
    out: Path,
    progress: Callable[[int, int, dict], None] | None = None,
) -> tuple[Path, list[dict]]:
    """Execute `plan` against an already loaded backend and persist the run.

    `execute(req)` performs one request and returns its record fields; the line
    written to requests.jsonl is {"phase": ..., **req.params, **fields}.
    Returns the run directory and all rows; the caller writes summary.json.
    """
    run_dir = new_run_dir(out)
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "env.json", capture_env(backend))

    rows: list[dict] = []
    with (run_dir / "requests.jsonl").open("w") as f:
        for i, req in enumerate(plan):
            row = {"phase": req.phase, **req.params, **execute(req)}
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if progress:
                progress(i, len(plan), row)
    return run_dir, rows


def measured(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["phase"] == "measured"]
