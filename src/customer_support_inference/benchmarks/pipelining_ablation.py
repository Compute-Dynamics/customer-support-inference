"""Pipelining Ablation — does a one-line mlx-lm patch remove the fixed end-of-generation cost?

Three engines on the same model and prompts:
- original: mlx-lm `stream_generate` as installed
- patched:  identical, except generate_step skips launching a step after the
            last token allowed by max_tokens (one line, see backends/mlx_patches.py)
- sync:     reference loop without pipelining (control, from Output Length Scaling)

Two stop conditions:
- length: end-of-sequence ignored, exactly N tokens (N in LEVELS); the patch can apply
- eos:    classification prompt, natural end-of-sequence; the patch cannot apply

All (stop, N, engine) cells are interleaved in a seeded random order within each
repetition.

Usage:
    uv run python -m customer_support_inference.benchmarks.pipelining_ablation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from customer_support_inference.benchmarks import baseline_a, output_length_scaling
from customer_support_inference.benchmarks.runner import (
    PlannedRequest,
    interleaved_cells,
    measured,
    run_experiment,
    write_json,
)
from customer_support_inference.core.stats import describe

MODEL_ID = "mlx-community/Qwen3-4B-4bit"
ENGINES = ["original", "patched", "sync"]
LEVELS = [1, 2, 8, 64]  # exact output lengths for stop="length"
EOS_MAX_TOKENS = 128
PROMPTS = {
    "length": output_length_scaling.MESSAGES,  # reply drafting, long natural output
    "eos": baseline_a.MESSAGES,  # classification, stops on its own after 1 token + EOS
}
DEFAULT_OUT = Path("experiments/level-1-characterization/pipelining-ablation/runs")
METRICS = ["tail_ms", "decode_ms", "ttft_ms", "e2e_ms"]


def record(result, stop: str, n_target: int | None) -> dict:
    d = result.to_dict()
    itl = np.diff(d["token_times_ms"]).tolist()
    d.update(
        n_target=n_target,
        exact_length=(d["generation_tokens"] == n_target) if n_target else None,
        itl_ms=itl,
        tpot_ms=float(np.median(itl[:-1])) if len(itl) >= 2 else None,
    )
    return d


def cells(levels=LEVELS, engines=ENGINES) -> list[dict]:
    out = [{"stop": "length", "n_target": n, "engine": e} for n in levels for e in engines]
    return out + [{"stop": "eos", "n_target": None, "engine": e} for e in engines]


def plan(warmup: int, reps: int, seed: int, levels=LEVELS, engines=ENGINES) -> list[PlannedRequest]:
    warm = [
        PlannedRequest("warmup", {"rep": -1, "stop": stop, "n_target": 8 if stop == "length" else None, "engine": e})
        for _ in range(warmup)
        for stop in ("length", "eos")
        for e in engines
    ]
    return warm + [PlannedRequest("measured", c) for c in interleaved_cells(cells(levels, engines), reps, seed)]


def summarize(rows: list[dict], levels=LEVELS, engines=ENGINES) -> dict:
    meas = measured(rows)
    out = {"cells": [], "identical_text_across_engines": True}
    for key in [("length", n) for n in levels] + [("eos", None)]:
        stop, n = key
        group = [r for r in meas if r["stop"] == stop and r["n_target"] == n]
        texts = {e: {r["text"] for r in group if r["engine"] == e} for e in engines}
        same = len({frozenset(t) for t in texts.values()}) == 1
        out["identical_text_across_engines"] &= same
        cell = {"stop": stop, "n_target": n, "identical_text": same, "engines": {}}
        for e in engines:
            rs = [r for r in group if r["engine"] == e]
            cell["engines"][e] = {m: describe([r[m] for r in rs]) for m in METRICS}
            tp = [r["tpot_ms"] for r in rs if r["tpot_ms"] is not None]
            cell["engines"][e]["tpot_ms"] = describe(tp) if tp else None
            cell["engines"][e]["generation_tokens"] = sorted({r["generation_tokens"] for r in rs})
            cell["engines"][e]["finish_reasons"] = sorted({str(r["finish_reason"]) for r in rs})
        out["cells"].append(cell)
    return out


def run(backend, warmup: int = 2, reps: int = 20, seed: int = 0, out: Path = DEFAULT_OUT,
        levels=LEVELS, verbose: bool = True):
    """Run on a loaded backend providing generate, generate_patched and generate_sync."""
    from customer_support_inference.backends.mlx_patches import patch_diff

    prompts = {stop: backend.build_prompt(m, enable_thinking=False) for stop, m in PROMPTS.items()}
    engines = {"original": backend.generate, "patched": backend.generate_patched, "sync": backend.generate_sync}
    config = {
        "benchmark": "pipelining_ablation",
        "backend": backend.name,
        "model_id": backend.model_id,
        "enable_thinking": False,
        "engines": ENGINES,
        "levels": list(levels),
        "eos_max_tokens": EOS_MAX_TOKENS,
        "reps": reps,
        "warmup": warmup,
        "seed": seed,
        "concurrency": 1,
        "sampling": "mlx-lm default (greedy, temp=0)",
        "patch": patch_diff(),
        "messages": PROMPTS,
        "prompts": prompts,
    }

    def execute(req):
        p = req.params
        if p["stop"] == "length":
            res = engines[p["engine"]](prompts["length"], p["n_target"], ignore_eos=True)
        else:
            res = engines[p["engine"]](prompts["eos"], EOS_MAX_TOKENS, ignore_eos=False)
        return record(res, p["stop"], p["n_target"])

    def progress(i, total, r):
        if verbose:
            print(
                f"[{i + 1:3d}/{total}] {r['phase']:8s} {r['stop']:6s} N={str(r['n_target']):>4s} "
                f"{r['engine']:8s} got={r['generation_tokens']:3d} ttft={r['ttft_ms']:6.1f} "
                f"decode={r['decode_ms']:7.1f} tail={r['tail_ms']:5.1f} ms"
            )

    run_dir, rows = run_experiment(backend, config, plan(warmup, reps, seed, levels), execute, out, progress)
    summary = summarize(rows, levels)
    write_json(run_dir / "summary.json", summary)
    return run_dir, rows, summary


def main() -> None:
    from customer_support_inference.backends.mlx_backend import MLXBackend

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    backend = MLXBackend(MODEL_ID)
    print(f"Loading {MODEL_ID} ...")
    backend.load()
    run_dir, _, summary = run(backend, args.warmup, args.reps, args.seed, args.out)

    print(f"\nResults: {run_dir}")
    print(f"{'stop':6s} {'N':>4s} {'engine':8s} {'tail p50':>9s} {'decode p50':>11s} {'TTFT p50':>9s} {'TPOT p50':>9s}")
    for c in summary["cells"]:
        for e, s in c["engines"].items():
            tp = s["tpot_ms"]["p50"] if s["tpot_ms"] else float("nan")
            print(
                f"{c['stop']:6s} {str(c['n_target']):>4s} {e:8s} {s['tail_ms']['p50']:9.1f} "
                f"{s['decode_ms']['p50']:11.1f} {s['ttft_ms']['p50']:9.1f} {tp:9.2f}"
            )
    print("identical text across engines:", summary["identical_text_across_engines"])


if __name__ == "__main__":
    main()
