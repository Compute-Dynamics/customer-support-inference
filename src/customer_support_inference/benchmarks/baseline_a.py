"""Runtime Stability (formerly Baseline A) — single-request latency stability.

Same prompt, concurrency 1, model loaded once. Warm-up requests are recorded
(phase="warmup") but excluded from the summary statistics, so the warm-up
effect can be analysed separately.

Usage:
    uv run python -m customer_support_inference.benchmarks.baseline_a
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from customer_support_inference.backends.base import Backend
from customer_support_inference.benchmarks.runner import (
    measured,
    run_experiment,
    warmup_then_measured,
    write_json,
)
from customer_support_inference.core.stats import describe

MODEL_ID = "mlx-community/Qwen3-4B-4bit"
EXPECTED = "billing"
MESSAGES = [
    {
        "role": "user",
        "content": (
            "Classify the following customer ticket.\n"
            "Available categories: billing, technical, refund, delivery, other.\n"
            "Return only the category name.\n\n"
            "Ticket: I was charged twice for my order."
        ),
    }
]
DEFAULT_OUT = Path("experiments/level-1-characterization/runtime-stability/runs")

METRICS = ["ttft_ms", "e2e_ms", "prefill_ms", "ttft_overhead_ms", "decode_ms", "peak_memory_gb"]


def record(result) -> dict:
    """Fields of one requests.jsonl line, derived from a backend result."""
    d = result.to_dict()
    d["ttft_overhead_ms"] = d["ttft_ms"] - d["prefill_ms"]
    d["correct"] = d["text"].lower() == EXPECTED
    return d


def summarize(rows: list[dict]) -> dict:
    meas = measured(rows)
    warmup = [r for r in rows if r["phase"] == "warmup"]
    k = min(10, len(meas) // 2)
    return {
        "stats": {m: describe([r[m] for r in meas]) for m in METRICS},
        "warmup": [{m: r[m] for m in ("index", "ttft_ms", "e2e_ms", "prefill_ms")} for r in warmup],
        "drift_ttft_ms": {
            f"first_{k}_mean": float(np.mean([r["ttft_ms"] for r in meas[:k]])),
            f"last_{k}_mean": float(np.mean([r["ttft_ms"] for r in meas[-k:]])),
        },
        "accuracy": sum(r["correct"] for r in meas) / len(meas),
        "distinct_outputs": sorted({r["text"] for r in meas}),
        "prompt_tokens": sorted({r["prompt_tokens"] for r in meas}),
        "generation_tokens": sorted({r["generation_tokens"] for r in meas}),
        "finish_reasons": sorted({str(r["finish_reason"]) for r in meas}),
    }


def run(
    backend: Backend,
    warmup: int = 3,
    iterations: int = 100,
    max_tokens: int = 128,
    out: Path = DEFAULT_OUT,
    verbose: bool = True,
) -> tuple[Path, list[dict], dict]:
    """Run the experiment on a loaded backend; returns (run_dir, rows, summary)."""
    prompt = backend.build_prompt(MESSAGES, enable_thinking=False)
    config = {
        "benchmark": "baseline_a",
        "backend": backend.name,
        "model_id": backend.model_id,
        "enable_thinking": False,
        "max_tokens": max_tokens,
        "concurrency": 1,
        "warmup": warmup,
        "iterations": iterations,
        "expected_output": EXPECTED,
        "sampling": "mlx-lm default (greedy, temp=0)",
        "messages": MESSAGES,
        "prompt": prompt,
    }
    plan = warmup_then_measured(warmup, ({"index": i} for i in range(iterations)))

    def progress(i, total, r):
        if verbose:
            print(
                f"[{r['phase']:8s} {r['index']:3d}] ttft={r['ttft_ms']:7.1f} ms  "
                f"e2e={r['e2e_ms']:7.1f} ms  out={r['text']!r}"
            )

    def execute(req):
        return record(backend.generate(prompt, max_tokens))

    run_dir, rows = run_experiment(backend, config, plan, execute, out, progress)
    summary = summarize(rows)
    write_json(run_dir / "summary.json", summary)
    return run_dir, rows, summary


def main() -> None:
    from customer_support_inference.backends.mlx_backend import MLXBackend

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    backend = MLXBackend(MODEL_ID)
    print(f"Loading {MODEL_ID} ...")
    backend.load()
    run_dir, _, summary = run(backend, args.warmup, args.iterations, args.max_tokens, args.out)

    print(f"\nResults: {run_dir}")
    print(f"{'metric':18s} {'mean':>9s} {'std':>8s} {'cv%':>6s} {'p50':>9s} {'p95':>9s} {'p99':>9s} {'max':>9s} {'out':>4s}")
    for m, s in summary["stats"].items():
        print(
            f"{m:18s} {s['mean']:9.2f} {s['std']:8.2f} {s['cv_pct'] or 0:6.2f} "
            f"{s['p50']:9.2f} {s['p95']:9.2f} {s['p99']:9.2f} {s['max']:9.2f} {s['outliers_3mad']:4d}"
        )
    print("warm-up TTFT (ms):", [round(w["ttft_ms"], 1) for w in summary["warmup"]])
    print("drift TTFT:", {k_: round(v, 1) for k_, v in summary["drift_ttft_ms"].items()})
    print("accuracy:", summary["accuracy"], "outputs:", summary["distinct_outputs"])


if __name__ == "__main__":
    main()
