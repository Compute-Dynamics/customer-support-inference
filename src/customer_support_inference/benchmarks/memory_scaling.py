"""Measure MLX memory by request length and generation phase."""

from __future__ import annotations

import argparse
import hashlib
import inspect
from pathlib import Path
from statistics import median
from unittest.mock import patch

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from customer_support_inference.backends.mlx_backend import MLXBackend
from customer_support_inference.benchmarks.input_length_scaling import ENGINE, build_inputs, replace_once
from customer_support_inference.benchmarks.output_length_scaling import MODEL_ID
from customer_support_inference.benchmarks.runner import (
    PlannedRequest,
    interleaved_cells,
    measured,
    run_experiment,
    write_json,
)

ROOT = Path("experiments/level-1-characterization/memory-scaling")
INPUT_LENGTHS = (46, 128, 256, 512, 1024, 2048, 4096, 8192)
OUTPUT_LENGTHS = (1, 209, 210, 211, 465, 466, 467)


def memory():
    return {
        "active_bytes": mx.get_active_memory(),
        "allocator_cache_bytes": mx.get_cache_memory(),
    }


def kv_state(cache):
    offsets = {layer.offset for layer in cache}
    capacities = {layer.keys.shape[2] if layer.keys is not None else 0 for layer in cache}
    if len(offsets) != 1 or len(capacities) != 1:
        raise ValueError("Expected identical KV lengths across Qwen3 layers")
    return {
        "positions": offsets.pop(),
        "capacity": capacities.pop(),
        "allocated_bytes": sum(layer.nbytes for layer in cache),
    }


def instrumented_step(probe):
    source = inspect.getsource(ENGINE.generate_step)
    # Force the logits before sampling and before queuing the first lookahead.
    source = replace_once(
        source,
        "            logits = logits[:, -1, :]\n",
        "            logits = logits[:, -1, :]\n"
        "            if input_tokens is prompt and prompt_processed_tokens == total_prompt_tokens - 1:\n"
        "                mx.eval(logits)\n"
        "                memory_probe('prefill', prompt_cache, stream)\n",
    )
    source = replace_once(
        source,
        "                mx.async_eval(next_y, next_logprobs)\n",
        "                mx.async_eval(next_y, next_logprobs)\n"
        "                memory_probe('decode', prompt_cache, stream)\n",
    )
    namespace = {**vars(ENGINE), "memory_probe": probe}
    exec(compile(source, ENGINE.__file__, "exec", dont_inherit=True), namespace)
    return namespace["generate_step"]


def generate(backend, prompt, output_tokens, cache):
    ids = []
    last = None
    for response in ENGINE.stream_generate(
        backend.model, backend.tokenizer, prompt,
        max_tokens=output_tokens, prompt_cache=cache,
        logits_processors=backend._eos_processors(True),
    ):
        ids.append(response.token)
        last = response
    if last is None or len(ids) != output_tokens or last.finish_reason != "length":
        raise ValueError(f"Expected {output_tokens} generated tokens, got {len(ids)}")
    return last.prompt_tokens, ids


def request(backend, prompt, length, output_tokens, scope):
    before = memory()
    cache = make_prompt_cache(backend.model)
    mx.reset_peak_memory()
    if scope == "whole":
        count, ids = generate(backend, prompt, output_tokens, cache)
        whole_peak = mx.get_peak_memory()
        phases = []
    else:
        phases = []

        def probe(phase, cache, stream):
            mx.synchronize(stream)
            phases.append({
                "phase": phase, **kv_state(cache), **memory(),
                "peak_bytes": mx.get_peak_memory(),
            })
            mx.reset_peak_memory()

        with patch.object(ENGINE, "generate_step", instrumented_step(probe)):
            count, ids = generate(backend, prompt, output_tokens, cache)
        whole_peak = None
        if [row["positions"] for row in phases] != list(range(length, length + output_tokens + 1)):
            raise ValueError("Phase probes missed one or more KV positions")

    final = {**kv_state(cache), **memory()}
    del cache
    after = memory()
    if count != length or final["positions"] != length + output_tokens:
        raise ValueError("Unexpected token count or final KV offset on the pipelined path")
    return {
        "before": before,
        "after": after,
        "final": final,
        "whole_peak_bytes": whole_peak,
        "phases": phases,
        "prompt_tokens": count,
        "generation_tokens": len(ids),
        "output_ids": ids,
    }


def summarize(rows, loaded):
    groups = {}
    for row in rows:
        key = (row["length"], row["output_tokens"], row["rep"])
        groups.setdefault(key, {})[row["scope"]] = row

    comparisons = []
    for (length, output_tokens, rep), pair in sorted(groups.items()):
        whole, diagnostic = pair["whole"], pair["phases"]
        if whole["output_ids"] != diagnostic["output_ids"] or whole["final"]["capacity"] != diagnostic["final"]["capacity"]:
            raise ValueError("Diagnostic execution changed tokens or final KV capacity")
        prefill, *decode = diagnostic["phases"]
        growth = [
            {"from": prior, "to": current}
            for prior, current in zip(diagnostic["phases"], decode)
            if prior["capacity"] != current["capacity"]
        ]
        comparisons.append({
            "length": length, "output_tokens": output_tokens, "rep": rep,
            "whole_peak_bytes": whole["whole_peak_bytes"],
            "prefill_peak_bytes": prefill["peak_bytes"],
            "decode_peak_bytes": max(row["peak_bytes"] for row in decode),
            "prefill_kv_bytes": prefill["allocated_bytes"],
            "final_kv_bytes": whole["final"]["allocated_bytes"],
            "active_after_bytes": whole["after"]["active_bytes"],
            "reusable_after_bytes": whole["after"]["allocator_cache_bytes"],
            "growth": growth,
        })
    return {
        "status": "complete",
        "model_loaded": loaded,
        "requests": len(rows),
        "comparisons": comparisons,
        "median_active_after_bytes": median(row["active_after_bytes"] for row in comparisons),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "confirmation"))
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")

    backend = MLXBackend(MODEL_ID)
    backend.load()
    loaded = memory()
    inputs = (46, 512) if args.stage == "pilot" else INPUT_LENGTHS
    outputs = (211,) if args.stage == "pilot" else OUTPUT_LENGTHS
    prompts = build_inputs(backend, inputs)
    cells = [{"length": length, "output_tokens": 32} for length in inputs]
    cells.extend({"length": 46, "output_tokens": tokens} for tokens in outputs)
    plan = [PlannedRequest("warmup", {"length": 46, "output_tokens": 1, "scope": "whole"})]
    for cell in interleaved_cells(cells, args.reps, args.seed):
        scopes = ("whole", "phases") if cell["rep"] % 2 == 0 else ("phases", "whole")
        plan.extend(PlannedRequest("measured", {**cell, "scope": scope}) for scope in scopes)

    def execute(entry):
        length, tokens, scope = (entry.params[key] for key in ("length", "output_tokens", "scope"))
        return request(backend, prompts[length][0], length, tokens, scope)

    config = {
        "experiment": "memory_scaling", "stage": args.stage, "seed": args.seed, "reps": args.reps,
        "concurrency": 1, "planned_measured_requests": len(plan) - 1, "model_loaded": loaded,
        "input_tokens": inputs, "output_tokens": outputs, "prefill_output_tokens": 32,
        "generate_step_sha256": hashlib.sha256(inspect.getsource(ENGINE.generate_step).encode()).hexdigest(),
    }
    folder, rows = run_experiment(
        backend, config, plan, execute, args.out,
        lambda index, total, row: print(index, total, row["length"], row["output_tokens"], row["scope"], flush=True),
    )
    write_json(folder / "summary.json", summarize(measured(rows), loaded))
    print(folder)


if __name__ == "__main__":
    main()
