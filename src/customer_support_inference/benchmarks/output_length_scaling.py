"""Output Length Scaling — decode cost as a function of generated tokens.

Same prompt, concurrency 1, model loaded once. The end-of-sequence tokens are
masked so every request generates exactly N tokens (finish_reason="length").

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
import json
import random
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import numpy as np

from customer_support_inference.backends.mlx_backend import MLXBackend
from customer_support_inference.benchmarks.common import capture_env, describe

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


def ban_tokens(token_ids: list[int]):
    """Logits processor that makes the given tokens impossible to sample."""
    ids = mx.array(sorted(token_ids))

    def processor(tokens: mx.array, logits: mx.array) -> mx.array:
        logits[:, ids] = -float("inf")
        return logits

    return processor


def row(phase: str, rep: int, engine: str, n_target: int, r) -> dict:
    d = r.to_dict()
    itl = np.diff(d["token_times_ms"]).tolist()  # inter-token latencies
    d.update(
        n_target=n_target,
        exact_length=d["generation_tokens"] == n_target,
        itl_ms=itl,
        # Steady-state TPOT: median ITL, excluding the last gap (end-of-generation work).
        tpot_ms=float(np.median(itl[:-1])) if len(itl) >= 2 else None,
        last_itl_ms=itl[-1] if itl else None,
    )
    d.pop("text")
    return {"phase": phase, "rep": rep, "engine": engine, **d}


def fit(rows: list[dict]) -> dict:
    """Weighted LS fit decode_ms = fixed + (N-1) * tpot, with a bootstrap 95 % CI.

    Noise grows with N, so residuals are weighted by 1/N; otherwise the largest
    N dominate and the intercept (the fixed cost) is poorly determined.
    """
    x = np.array([r["n_target"] - 1 for r in rows], dtype=float)
    y = np.array([r["decode_ms"] for r in rows], dtype=float)
    w = 1.0 / np.array([r["n_target"] for r in rows], dtype=float)

    def ols(idx):
        slope, intercept = np.polyfit(x[idx], y[idx], 1, w=w[idx])
        return float(slope), float(intercept)

    slope, intercept = ols(np.arange(len(x)))
    resid = y - (intercept + slope * x)
    r2 = 1 - resid.var() / y.var()
    rng = np.random.default_rng(0)
    boot = [ols(rng.integers(0, len(x), len(x))) for _ in range(2000)]
    s_lo, s_hi = np.percentile([b[0] for b in boot], [2.5, 97.5])
    i_lo, i_hi = np.percentile([b[1] for b in boot], [2.5, 97.5])
    return {
        "tpot_ms": slope,
        "tpot_ci95": [float(s_lo), float(s_hi)],
        "fixed_ms": intercept,
        "fixed_ci95": [float(i_lo), float(i_hi)],
        "r2": float(r2),
        "n": len(x),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--out", type=Path, default=Path("experiments/level-1-characterization/output-length-scaling/runs")
    )
    args = p.parse_args()

    backend = MLXBackend(MODEL_ID)
    print(f"Loading {MODEL_ID} ...")
    backend.load()
    prompt = backend.build_prompt(MESSAGES, enable_thinking=False)
    eos_ids = sorted(backend.tokenizer.eos_token_ids)
    processors = [ban_tokens(eos_ids)]

    def run(engine: str, n: int):
        if engine == "sync":
            return backend.generate_sync(prompt, n, processors)
        return backend.generate(prompt, n, logits_processors=processors)

    run_dir = args.out / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    schedule = []
    for rep in range(args.reps):
        cells = [(e, n) for e in ENGINES for n in LEVELS]
        rng.shuffle(cells)
        schedule += [(rep, e, n) for e, n in cells]

    config = {
        "benchmark": "output_length_scaling",
        "backend": backend.name,
        "model_id": MODEL_ID,
        "enable_thinking": False,
        "levels": LEVELS,
        "engines": ENGINES,
        "reps": args.reps,
        "warmup": args.warmup,
        "seed": args.seed,
        "concurrency": 1,
        "eos_masked": eos_ids,
        "sampling": "mlx-lm default (greedy, temp=0)",
        "messages": MESSAGES,
        "prompt": prompt,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    (run_dir / "env.json").write_text(json.dumps(capture_env(backend), indent=2))

    rows: list[dict] = []
    with (run_dir / "requests.jsonl").open("w") as f:
        warm = [("warmup", -1, e, 16) for _ in range(args.warmup) for e in ENGINES]
        plan = warm + [("measured", rep, e, n) for rep, e, n in schedule]
        for i, (phase, rep, engine, n) in enumerate(plan):
            r = row(phase, rep, engine, n, run(engine, n))
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(
                f"[{i + 1:3d}/{len(plan)}] {phase:8s} {engine:9s} N={n:4d} got={r['generation_tokens']:4d} "
                f"ttft={r['ttft_ms']:6.1f} decode={r['decode_ms']:8.1f} tail={r['tail_ms']:5.1f} ms"
            )

    measured = [r for r in rows if r["phase"] == "measured"]
    summary = {"all_exact_length": all(r["exact_length"] for r in measured), "engines": {}}
    for engine in ENGINES:
        er = [r for r in measured if r["engine"] == engine]
        per_level = {}
        for n in LEVELS:
            rs = [r for r in er if r["n_target"] == n]
            per_level[n] = {
                "decode_ms": describe([r["decode_ms"] for r in rs]),
                "e2e_ms": describe([r["e2e_ms"] for r in rs]),
                "ttft_ms": describe([r["ttft_ms"] for r in rs]),
                "tail_ms": describe([r["tail_ms"] for r in rs]),
                "tpot_ms": describe([r["tpot_ms"] for r in rs]) if n >= 3 else None,
            }
        summary["engines"][engine] = {"fit": fit(er), "per_level": per_level}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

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
