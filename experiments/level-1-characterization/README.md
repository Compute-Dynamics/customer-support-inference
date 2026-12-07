# Level 1 — Characterization

**Goal**: understand how the inference engine behaves before changing anything. Each experiment isolates
one variable on a fixed model, backend and machine, and measures how latency, throughput or memory
respond.

| Experiment | Scientific question | Status |
|---|---|---|
| [Runtime Stability](runtime-stability/report.md) | Is performance stable? | Done |
| [Output Length Scaling](output-length-scaling/report.md) | What does decoding cost? | Done |
| [Pipelining Ablation](pipelining-ablation/report.md) | Does a one-line mlx-lm patch remove the 14 ms fixed cost? | Done |
| [Input Length Scaling](input-length-scaling/report.md) | How does prefill cost grow with prompt length? | Done |
| [Cold Start Profiling](cold-start-profiling/report.md) | Why is the first request slow? | Complete |
| [Memory Scaling](memory-scaling/report.md) | How does memory grow? | Complete |

## Key findings so far

- Single-request TTFT is **128.0 ms ± 3.9 ms** with a CV of ~1 % under good conditions; variance comes
  from the environment, not the model.
- The first request after loading is **3.7× slower**; one warm-up request removes the penalty.
- Decode costs **18.9 ms per token** (memory-bandwidth bound, ~80 % of peak) plus a **14 ms fixed cost**
  caused by mlx-lm's one-step-ahead pipelining; for short outputs this fixed cost dominates.
- **One line of mlx-lm** causes that fixed cost on `max_tokens` stops: patching it removes the 14 ms with
  identical outputs and no per-token cost. End-of-sequence stops keep it (inherent to pipelining).

## Shared setup

Unless stated otherwise: `mlx-community/Qwen3-4B-4bit` (INT4) on MLX, Apple M3 Pro (18 GB), concurrency
1, in-process measurement, thinking disabled.
