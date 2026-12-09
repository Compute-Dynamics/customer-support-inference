"""Output Length Scaling — decode cost as a function of generated tokens.

Same prompt, concurrency 1, model loaded once. End-of-sequence is ignored so
every request generates exactly N tokens (finish_reason="length").

Two engines are compared at every N:
- pipelined: mlx-lm `stream_generate` (builds step n+1 before returning token n)
- sync:      reference greedy loop without that one-step-ahead pipelining (control)

All (engine, N) cells are interleaved in a seeded random order within each
repetition so slow drift cannot be confused with an effect of N or engine.

Model fitted per engine:  decode_ms(N) = fixed_ms + (N - 1) * tpot_ms

Usage:
    uv run python -m customer_support_inference.benchmarks.output_length_scaling
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from customer_support_inference.backends.base import Backend
from customer_support_inference.benchmarks.runner import (
    PlannedRequest,
    interleaved_cells,
    measured,
    run_experiment,
    write_json,
)
from customer_support_inference.core.stats import describe, linear_fit

MODEL_ID = "mlx-community/Qwen3-4B-4bit"
LEVELS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
ENGINES = ["pipelined", "sync"]
MESSAGES = [
    {
        "role": "user",
        "content": (
            "You are a customer support agent. Write a detailed, polite reply to the "
            "following customer ticket, explaining the next steps.\n\n"
            "Ticket: I was charged twice for my order."
        ),
    }
]
DEFAULT_OUT = Path("experiments/level-1-characterization/output-length-scaling/runs")


def inter_token_stats(token_times_ms: list[float]) -> dict:
    itl = np.diff(token_times_ms).tolist()
    return {
        "itl_ms": itl,
        # Exclude the last gap, which includes end-of-generation work.
        "tpot_ms": float(np.median(itl[:-1])) if len(itl) >= 2 else None,
        "last_itl_ms": itl[-1] if itl else None,
    }


def record(result, n_target: int) -> dict:
    """Fields of one requests.jsonl line, derived from a backend result."""
    d = result.to_dict()
    d.update(
        n_target=n_target,
        exact_length=d["generation_tokens"] == n_target,
        **inter_token_stats(d["token_times_ms"]),
    )
    d.pop("text")
    return d


def fit(rows: list[dict]) -> dict:
    """Weighted LS fit decode_ms = fixed + (N-1) * tpot, with a bootstrap 95 % CI.

    Noise grows with N, so residuals are weighted by 1/N; otherwise the largest
    N dominate and the intercept (the fixed cost) is poorly determined.
    """
    f = linear_fit(
        [r["n_target"] - 1 for r in rows],
        [r["decode_ms"] for r in rows],
        weights=[1.0 / r["n_target"] for r in rows],
    )
    return {
        "tpot_ms": f["slope"],
        "tpot_ci95": f["slope_ci95"],
        "fixed_ms": f["intercept"],
        "fixed_ci95": f["intercept_ci95"],
        "r2": f["r2"],
        "n": f["n"],
    }


def plan(warmup: int, reps: int, seed: int, levels=LEVELS, engines=ENGINES) -> list[PlannedRequest]:
    warm = [
        PlannedRequest("warmup", {"rep": -1, "engine": e, "n_target": 16})
        for _ in range(warmup)
        for e in engines
    ]
    cells = [{"engine": e, "n_target": n} for e in engines for n in levels]
    return warm + [PlannedRequest("measured", c) for c in interleaved_cells(cells, reps, seed)]


def summarize(rows: list[dict], levels=LEVELS, engines=ENGINES) -> dict:
    meas = measured(rows)
    summary = {"all_exact_length": all(r["exact_length"] for r in meas), "engines": {}}
    for engine in engines:
        er = [r for r in meas if r["engine"] == engine]
        per_level = {}
        for n in levels:
            rs = [r for r in er if r["n_target"] == n]
            per_level[n] = {
                "decode_ms": describe([r["decode_ms"] for r in rs]),
                "e2e_ms": describe([r["e2e_ms"] for r in rs]),
                "ttft_ms": describe([r["ttft_ms"] for r in rs]),
                "tail_ms": describe([r["tail_ms"] for r in rs]),
                "tpot_ms": describe([r["tpot_ms"] for r in rs]) if n >= 3 else None,
            }
        summary["engines"][engine] = {"fit": fit(er), "per_level": per_level}
    return summary


def run(
    backend: Backend,
    warmup: int = 3,
    reps: int = 15,
    seed: int = 0,
    out: Path = DEFAULT_OUT,
    levels=LEVELS,
    verbose: bool = True,
) -> tuple[Path, list[dict], dict]:
    """Run the experiment on a loaded backend; returns (run_dir, rows, summary).

    The backend must also provide `generate_sync` (the non-pipelined control).
    """
    prompt = backend.build_prompt(MESSAGES, enable_thinking=False)
    engines = {"pipelined": backend.generate, "sync": backend.generate_sync}
    config = {
        "benchmark": "output_length_scaling",
        "backend": backend.name,
        "model_id": backend.model_id,
        "enable_thinking": False,
        "levels": list(levels),
        "engines": ENGINES,
        "reps": reps,
        "warmup": warmup,
        "seed": seed,
        "concurrency": 1,
        "eos_masked": sorted(getattr(backend, "eos_token_ids", []) or []),
        "sampling": "mlx-lm default (greedy, temp=0)",
        "messages": MESSAGES,
        "prompt": prompt,
    }

    def execute(req):
        n = req.params["n_target"]
        return record(engines[req.params["engine"]](prompt, n, ignore_eos=True), n)

    def progress(i, total, r):
        if verbose:
            print(
                f"[{i + 1:3d}/{total}] {r['phase']:8s} {r['engine']:9s} N={r['n_target']:4d} "
                f"got={r['generation_tokens']:4d} ttft={r['ttft_ms']:6.1f} "
                f"decode={r['decode_ms']:8.1f} tail={r['tail_ms']:5.1f} ms"
            )

    run_dir, rows = run_experiment(
        backend, config, plan(warmup, reps, seed, levels), execute, out, progress
    )
    summary = summarize(rows, levels)
    write_json(run_dir / "summary.json", summary)
    return run_dir, rows, summary


def main() -> None:
    from customer_support_inference.backends.mlx_backend import MLXBackend

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    backend = MLXBackend(MODEL_ID)
    print(f"Loading {MODEL_ID} ...")
    backend.load()
    run_dir, _, summary = run(backend, args.warmup, args.reps, args.seed, args.out)

    print(f"\nResults: {run_dir}")
    for engine, es in summary["engines"].items():
        f_ = es["fit"]
        print(
            f"\n[{engine}] decode = {f_['fixed_ms']:.1f} ms + (N-1) x {f_['tpot_ms']:.2f} ms  "
            f"(R2={f_['r2']:.5f}; CI tpot {np.round(f_['tpot_ci95'], 2).tolist()}, "
            f"fixed {np.round(f_['fixed_ci95'], 1).tolist()})"
        )
        print(f"{'N':>4s} {'decode p50':>10s} {'tail p50':>9s} {'TPOT p50':>9s} {'TTFT p50':>9s}")
        for n, s_ in es["per_level"].items():
            tp = s_["tpot_ms"]["p50"] if s_["tpot_ms"] else float("nan")
            print(
                f"{n:4d} {s_['decode_ms']['p50']:10.1f} {s_['tail_ms']['p50']:9.1f} "
                f"{tp:9.2f} {s_['ttft_ms']['p50']:9.1f}"
            )
    print("\nall exact length:", summary["all_exact_length"])


if __name__ == "__main__":
    main()
