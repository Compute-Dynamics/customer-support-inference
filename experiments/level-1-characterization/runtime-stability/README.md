# Runtime Stability — Protocol

> Level 1 · Characterization · formerly "Baseline A"

## Question

How **stable** is the inference latency of Qwen3-4B on an M3 Pro when the exact same request is
repeated, one at a time, without reloading the model?

## Objectives

1. Measure the stability of TTFT and end-to-end (E2E) latency.
2. Quantify the warm-up (cold start) effect.
3. Identify sources of variation.
4. Establish a hardware and software reference for the following experiments.

## Protocol

| Variable | Setting |
|---|---|
| Model | `mlx-community/Qwen3-4B-4bit` (INT4), revision `4dcb3d1` |
| Backend | MLX (`mlx` 0.32.5, `mlx-lm` 0.32.2), in-process call (no HTTP server) |
| Hardware | Apple M3 Pro, 18 GB, 6 P-cores + 6 E-cores, macOS 26.3 |
| Thinking mode | Disabled (`enable_thinking=False`) |
| Input | Same customer ticket (48 tokens after chat template) |
| Sampling | Greedy (temperature 0, `mlx-lm` default) |
| Max tokens | 128 |
| Concurrency | 1 |
| Warm-up | 3 requests (recorded, excluded from statistics) |
| Iterations | 100 measured requests per run |
| Repetitions | 3 reference runs, each in a fresh process (model reloaded) |
| Expected output | `billing` |

**Prompt**:

```
Classify the following customer ticket.
Available categories: billing, technical, refund, delivery, other.
Return only the category name.

Ticket: I was charged twice for my order.
```

## Metrics

All timings are host-side, wall-clock, using `time.perf_counter_ns`.

| Metric | Definition |
|---|---|
| **TTFT** | From the `generate()` call to the first token yielded by `stream_generate` (tokenization + prefill + first sampling step + detokenization) |
| **Prefill** | Prompt processing time reported by `mlx-lm` (`prompt_tokens / prompt_tps`) |
| **Overhead** | TTFT − prefill |
| **Decode** | E2E − TTFT (here: 1 decode step + end-of-sequence handling) |
| **E2E** | From the `generate()` call to the last response |
| **Peak memory** | `mx.get_peak_memory()`, reset before each request (includes weights) |
| **Accuracy** | Output == `billing` |
| **Outliers** | Distance to the median greater than 3 scaled MADs (`3 × 1.4826 × MAD`) |

## Reference-run criterion

A run is a **reference** run if the code was committed when it ran (`env.json` → `git_dirty: false`)
and the model revision was recorded. Other runs are **exploratory**: they stay in `runs/` but are
excluded from reference statistics.

## Reproduce

```bash
make bench     # one run → runs/<timestamp>/
make figures   # regenerate figures/ and figures/results.md
make viz       # interactive exploration (marimo, open in Safari or Chrome)
```

Recommended conditions: on AC power, low power mode off, as few applications open as possible.

## Contents

| Path | Content |
|---|---|
| `runs/<timestamp>/config.json` | Exact configuration and prompt |
| `runs/<timestamp>/env.json` | Hardware, OS, versions, model revision, git commit, power source |
| `runs/<timestamp>/requests.jsonl` | One line per request (warm-up included), per-token timestamps |
| `runs/<timestamp>/summary.json` | Per-run statistics |
| `figures/` | Publication figures and results table (generated) |
| [`report.md`](report.md) | Analysis of the results |
