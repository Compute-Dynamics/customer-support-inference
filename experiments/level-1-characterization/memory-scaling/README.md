# Memory Scaling

Measure active MLX memory while processing one support ticket at a time on Apple Metal. The experiment keeps the model and generation path fixed. It varies prompt length and generated length in separate sweeps. [Results](report.md)

## Reproduce the experiment

From the repository root, use a Mac with Metal access and the Qwen3-4B-4bit weights in the local Hugging Face cache.

```sh
export HF_HUB_OFFLINE=1
uv run --offline python -m customer_support_inference.benchmarks.memory_scaling pilot --reps 1
uv run --offline python -m customer_support_inference.benchmarks.memory_scaling confirmation --seed 41
uv run --offline python -m customer_support_inference.benchmarks.memory_scaling confirmation --seed 82
uv run --offline python -m customer_support_inference.benchmarks.memory_scaling confirmation --seed 123 --reps 1
```

Each confirmation starts a fresh process, loads the weights, and runs a short warm-up. Each block covers eight input lengths with 32 output tokens and seven output lengths with a 46-token input. The first two sessions run two blocks each and the third runs one. The order of cells is randomized within each block. Within each cell, the order of the standard and diagnostic passes reverses between blocks. Each pair uses a fresh KV cache per request and emits the same greedy output token IDs. Suppress EOS to hold output length fixed.

To check the raw records and regenerate the figure, pass the confirmation directories to the analysis script.

```sh
MPLBACKEND=Agg uv run --offline python \
  experiments/level-1-characterization/memory-scaling/analyze.py \
  path/to/first-confirmation path/to/second-confirmation path/to/third-confirmation
```

## Measurement boundaries

| Counter | Boundary |
| --- | --- |
| Model loaded | Active MLX memory after loading and evaluating the model parameters, before any request. |
| Whole-request peak | Highest active MLX allocation after one reset at request entry. The normal pipelined generation runs to completion. |
| Diagnostic prefill peak | Highest active allocation from request entry until the final prompt logits are materialized. Includes preparation work before the forward pass. |
| Diagnostic decode peak | Maximum of the per-step peaks from the first sampling and lookahead through the last queued generation step. Each probe synchronizes the generation stream. |
| KV occupancy and capacity | The layer cache offset and allocated sequence dimension at the checkpoint. The allocated bytes sum the key and value arrays across layers. |
| Memory after release | Active and recyclable MLX allocations after stream completion and release of the cache reference. |

The diagnostic pass synchronizes the final prompt logits before sampling and synchronizes after each queued decode step. The extra barriers and earlier evaluation can change tensor lifetimes and memory reuse. Compare its peaks to the standard pass and use the standard peak for sizing the unmodified request. MLX active memory excludes recyclable allocator buffers and gives no system-wide footprint. The logged final cache offset can include a queued lookahead step, so use the recorded offset to locate cache growth.

The runner flushes each request to `requests.jsonl`. A run with missing rows or a missing completion summary is incomplete. Keep its artifacts and use a new run directory on retry. The analysis checks the request count, token parity, phase boundaries, cache geometry, and summary values against the raw rows.
