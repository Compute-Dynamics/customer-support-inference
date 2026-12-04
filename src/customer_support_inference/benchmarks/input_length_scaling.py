"""Measure prompt-length scaling on the normal MLX-LM streaming path."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import time
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache

from customer_support_inference.backends.mlx_backend import MLXBackend
from customer_support_inference.backends.mlx_patches import ORIGINAL_LINE, PATCHED_LINE
from customer_support_inference.benchmarks.output_length_scaling import MESSAGES, MODEL_ID
from customer_support_inference.benchmarks.runner import (
    PlannedRequest,
    interleaved_cells,
    measured,
    run_experiment,
    write_json,
)

ENGINE = importlib.import_module("mlx_lm.generate")
ROOT = Path("experiments/level-1-characterization/input-length-scaling")
GRID = (46, 128, 256, 512, 1024, 2048, 2049, 2050, 4096, 8192)
TOKENS = 32


def variant(mode):
    source = inspect.getsource(ENGINE.generate_step)
    if mode == "isolated":
        # Evaluate the first-step logits before sampling and pipelining.
        old = "            logits = logits[:, -1, :]\n"
        new = old + (
            "            if prompt_processed_tokens == total_prompt_tokens - 1 and not first_logits_ready:\n"
            "                mx.eval(logits)\n"
            "                first_logits_ready.append(True)\n"
            "                prompt_progress_callback(-1, total_prompt_tokens)\n"
        )
        source = replace_once(source, old, new)
        old = "    with mx.stream(stream):\n        total_prompt_tokens"
        source = replace_once(source, old, "    first_logits_ready = []\n\n" + old)
    if mode in {"first", "whole"}:
        # Match the one-token reference in Pipelining Ablation after its patch.
        source = replace_once(source, ORIGINAL_LINE, PATCHED_LINE)
    if mode == "whole":
        # Send all prompt tokens through the first _step. Keep its sampler,
        # lookahead, and stream_generate unchanged.
        old = "        while total_prompt_tokens - prompt_processed_tokens > 1:"
        start = source.index(old)
        end = source.index("        y, logprobs = _step", start)
        source = source[:start] + source[end:]
    namespace = dict(vars(ENGINE))
    exec(compile(source, ENGINE.__file__, "exec", dont_inherit=True), namespace)
    return namespace["generate_step"]


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected MLX-LM generate_step source around {old!r}")
    return source.replace(old, new)


def encode(tokenizer, prompt):
    add_special = tokenizer.bos_token is None or not prompt.startswith(tokenizer.bos_token)
    return tokenizer.encode(prompt, add_special_tokens=add_special)


def build_inputs(backend, lengths):
    prompts = {}
    base = backend.build_prompt(MESSAGES)
    for length in lengths:
        candidate = base.replace("Ticket:", (" context" * (length - 46)) + "\nTicket:") if length > 46 else base
        # The newline changes the base token count by a tokenizer-dependent amount.
        if length > 46:
            delta = length - len(encode(backend.tokenizer, candidate))
            candidate = base.replace("Ticket:", (" context" * (length - 46 + delta)) + "\nTicket:")
        ids = encode(backend.tokenizer, candidate)
        if len(ids) != length:
            raise ValueError(f"Expected {length} input IDs, got {len(ids)}")
        prompts[length] = candidate, ids
    return prompts


def request(backend, prompt, ids, mode, step_size, max_tokens, variants):
    def elapsed():
        return (time.perf_counter_ns() - start) / 1e6

    marks = []

    def mark(processed, total):
        marks.append((processed, elapsed()))

    kwargs = {
        "prefill_step_size": step_size,
        "logits_processors": backend._eos_processors(True),
    }
    cache = None
    if mode in {"callback", "isolated"}:
        kwargs["prompt_progress_callback"] = mark

    start = time.perf_counter_ns()
    if mode == "ids":
        tokenized = encode(backend.tokenizer, prompt)
        tokenize_ms = elapsed()
        if tokenized != ids:
            raise ValueError("Tokenization changed between requests")
        prompt = mx.array(ids)
    else:
        tokenize_ms = None

    token_times = []
    output_ids = []
    mx.reset_peak_memory()
    active_before = mx.get_active_memory()
    with patch.object(ENGINE, "generate_step", variants.get(mode, ENGINE.generate_step)):
        wall_start = time.time()
        start = time.perf_counter_ns()
        if mode in {"callback", "isolated"}:
            cache = make_prompt_cache(backend.model)
            kwargs["prompt_cache"] = cache
        for response in ENGINE.stream_generate(
            backend.model, backend.tokenizer, prompt, max_tokens=max_tokens, **kwargs
        ):
            token_times.append(elapsed())
            output_ids.append(response.token)
        e2e_ms = elapsed()
    if response.prompt_tokens != len(ids) or len(output_ids) != max_tokens or response.finish_reason != "length":
        raise ValueError("Prompt length or forced output length did not match the request")
    times = dict(marks)
    return {
        "prompt_tokens": response.prompt_tokens,
        "generation_tokens": len(output_ids),
        "output_ids": output_ids,
        "token_times_ms": token_times,
        "wall_start_unix": wall_start,
        "tokenize_ms": tokenize_ms,
        "ttft_ms": token_times[0],
        "e2e_ms": e2e_ms,
        "tail_ms": e2e_ms - token_times[-1],
        "tpot_ms": float(np.median(np.diff(token_times)[2:-1])) if max_tokens >= 5 else None,
        "prompt_tps": response.prompt_tps,
        "prefill_ms": len(ids) / response.prompt_tps * 1000,
        "prefix_ms": times[len(ids) - 1] - times[0] if marks else None,
        "isolated_prefill_ms": times[-1] - times[0] if -1 in times else None,
        "marks": marks,
        "peak_memory_gb": mx.get_peak_memory() / 1e9,
        "active_before_bytes": active_before,
        "kv_allocated_bytes": sum(c.nbytes for c in cache) if cache is not None else None,
    }


def cells_for(stage, lengths, trace, alternate_step=1536):
    if stage == "pilot":
        return [(length, mode, 2048) for length in lengths for mode in ("text", "ids", "callback", "isolated")]
    if stage == "mechanism":
        return [(length, "text", size) for length in lengths for size in (alternate_step, 2048)] + [(46, mode, 2048) for mode in ("first", "whole")]
    return [(length, trace, 2048) for length in lengths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "main", "mechanism", "replicate"))
    parser.add_argument("--lengths", nargs="+", type=int)
    parser.add_argument("--reps", type=int)
    parser.add_argument("--trace", choices=("callback", "isolated"), default="callback")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alternate-step", type=int, default=1536)
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    defaults = {
        "pilot": (46, 512, 2049, 2050),
        "main": GRID,
        "mechanism": (46, args.alternate_step + 1, args.alternate_step + 2, 2049, 2050),
        "replicate": GRID,
    }
    if args.alternate_step < 45 or args.alternate_step == 2048:
        parser.error("Use an alternate step of at least 45 tokens, distinct from 2048.")
    lengths = sorted(set(args.lengths or defaults[args.stage]))
    if args.stage == "mechanism":
        lengths = sorted(set(lengths) | {46})
    reps = args.reps if args.reps is not None else (5 if args.stage == "pilot" else 8)
    if reps < 1 or lengths[0] < 46:
        parser.error("Use positive repetitions and lengths of at least 46 tokens.")
    cells = [
        {"length": length, "mode": mode, "step_size": size,
         "output_tokens": 1 if mode in {"first", "whole"} else TOKENS}
        for length, mode, size in cells_for(args.stage, lengths, args.trace, args.alternate_step)
    ]
    backend = MLXBackend(MODEL_ID)
    backend.load()
    prompts = build_inputs(backend, lengths)
    variants = {mode: variant(mode) for mode in ("first", "whole", "isolated") if any(c["mode"] == mode for c in cells)}
    warmup = [PlannedRequest("warmup", cell) for cell in interleaved_cells(cells, 2, args.seed)]
    plan = warmup + [PlannedRequest("measured", cell) for cell in interleaved_cells(cells, reps, args.seed)]

    def execute(req):
        length, mode, size = (req.params[k] for k in ("length", "mode", "step_size"))
        try:
            return request(backend, *prompts[length], mode, size, req.params["output_tokens"], variants)
        except (MemoryError, RuntimeError) as error:
            mx.clear_cache()
            return {"error": str(error), "error_type": type(error).__name__}

    def progress(i, total, row):
        if i % len(cells) == len(cells) - 1 or "error" in row:
            print(f"{args.stage}: {i + 1}/{total} ({row.get('error', 'ok')})", flush=True)

    config = {
        "stage": args.stage, "seed": args.seed, "reps": reps, "warmup_per_cell": 2,
        "max_tokens": TOKENS, "linear_ratio_band": [1.8, 2.2], "cells": cells,
        "benchmark_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "generate_step_sha256": hashlib.sha256(inspect.getsource(ENGINE.generate_step).encode()).hexdigest(),
        "inputs": {length: ids for length, (_, ids) in prompts.items()},
    }
    run_dir, rows = run_experiment(backend, config, plan, execute, args.out, progress)
    summaries = []
    for cell in cells:
        group = [r for r in measured(rows) if all(r[k] == v for k, v in cell.items())]
        successes = [r for r in group if "error" not in r]
        medians = {}
        for key in ("ttft_ms", "prefill_ms", "prefix_ms", "isolated_prefill_ms", "tokenize_ms", "tpot_ms", "peak_memory_gb"):
            values = [r[key] for r in successes if r[key] is not None]
            medians[key] = float(np.median(values)) if values else None
        summaries.append({**cell, **medians, "ok": len(successes), "errors": len(group) - len(successes)})
    write_json(run_dir / "summary.json", summaries)
    print(run_dir, flush=True)


if __name__ == "__main__":
    main()
