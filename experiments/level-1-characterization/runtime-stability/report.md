# Runtime Stability: Single-Request Latency on Apple M3 Pro

Level 1 · Characterization · formerly "Baseline A"

By the Compute Dynamics team · 2026-12-03 · commit `579111c`

## Table of Contents
- [Runtime Stability: Single-Request Latency on Apple M3 Pro](#runtime-stability-single-request-latency-on-apple-m3-pro)
  - [Table of Contents](#table-of-contents)
  - [TL;DR](#tldr)
  - [Introduction](#introduction)
  - [Setup](#setup)
  - [Evaluation](#evaluation)
    - [Results](#results)
    - [Warm-Up Effect](#warm-up-effect)
    - [Stability Over Time](#stability-over-time)
    - [Latency Distribution](#latency-distribution)
    - [Where the Time Goes](#where-the-time-goes)
    - [Run-to-Run Variance](#run-to-run-variance)
  - [Limitations](#limitations)
  - [How to Reproduce](#how-to-reproduce)
  - [Next Steps](#next-steps)

## TL;DR

- **Warm-up.** After model load, the first request took 429–497 ms to produce the first token.
  The second took 125–139 ms. Warm up the model before serving traffic. The cause of the extra time is unknown.
- **Stability.** Time to first token (TTFT) varied little in two of three reference runs
  (1.1–1.3% coefficient of variation). In the third, median TTFT rose from 127.8 to 144.7 ms
  for about 7.5 seconds. The effect of other processes was not measured.
- **Prefill.** In the exploratory run, median prefill was 124.8 ms, about 99.5% of median TTFT
  and 79% of median end-to-end latency. The reference runs showed similar shares. The model
  processes all 48 prompt tokens before emitting the one-token label `billing`.

## Introduction

Before comparing backends, quantizations or concurrency levels, we need to know how much a single
measurement can be trusted. This experiment answers the simplest possible question: if the **exact same
request** is sent **one at a time** to a model that stays loaded, how much does latency vary, and why?

The result is the reference every later experiment is compared against, and the noise floor below
which a difference cannot be called an improvement.

## Setup

| Item | Setting |
|---|---|
| Model | `mlx-community/Qwen3-4B-4bit` (INT4), revision `4dcb3d1` |
| Backend | MLX (`mlx` 0.32.5, `mlx-lm` 0.32.2), in-process, no HTTP server |
| Hardware | Apple M3 Pro, 18 GB unified memory, 6 P-cores + 6 E-cores, macOS 26.3, AC power |
| Workload | One customer ticket to classify into 5 categories (48 prompt tokens), thinking disabled |
| Decoding | Greedy, max 128 tokens; expected output `billing` (2 generated tokens incl. EOS) |
| Load | Concurrency 1, 3 warm-up + 100 measured requests per run |
| Repetitions | 3 reference runs, each in a fresh process (model reloaded), committed code |

Metric definitions and the full protocol are in [README.md](README.md). Timings are host-side
wall-clock: **TTFT** ends at the first streamed token, **prefill** is reported by `mlx-lm`,
**decode** is E2E − TTFT.

## Evaluation

### Results

| Run | Type | Cold TTFT | TTFT p50 | p95 | p99 | max | CV | E2E p50 | Decode p50 | Outliers | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `20261203-152713` | exploratory | 541 | 125.4 | 133.0 | 144.0 | 150.7 | 3.2 % | 158.9 | 33.4 | 11 | 100 % |
| `20261203-154418` | reference | 495 | 132.5 | 151.2 | 159.2 | 166.8 | 7.2 % | 171.3 | 39.0 | 1 | 100 % |
| `20261203-154450` | reference | 497 | 126.0 | 128.3 | 129.8 | 132.8 | 1.1 % | 158.9 | 33.2 | 2 | 100 % |
| `20261203-154519` | reference | 429 | 125.4 | 128.4 | 132.4 | 134.4 | 1.3 % | 158.4 | 33.1 | 6 | 100 % |

<p align="center"><sub><em>Table 1: Per-run results, in ms. Reference runs were recorded from a clean, committed tree. Reference TTFT p50 across runs: 128.0 ms ± 3.9 ms (CV 3.1 %). Pooled over 300 reference requests: p50 126.3 ms, p95 146.5 ms, p99 153.1 ms. Peak memory is constant at 2.54 GB, weights included.</em></sub></p>

### Warm-Up Effect

<div align="center">
<img src="figures/02_warmup_effect.svg" width="800">
</div>
<p align="center"><sub><em>Figure 1: TTFT of the first request after model load (cold) versus the steady-state median, per reference run. The cold request is 3.7× slower on average.</em></sub></p>

The first request after loading takes **429–497 ms**. The second is already at 125–139 ms, so **a
single warm-up request is enough**; the protocol's three leave a margin. The likely cause, not
verified, is Metal kernel compilation and buffer allocation on the first MLX call. In production, a
freshly loaded model should receive a warm-up request before serving this workload.

### Stability Over Time

<div align="center">
<img src="figures/01_ttft_timeline.svg" width="1000">
</div>
<p align="center"><sub><em>Figure 2: TTFT of every request in the three reference runs, on a common scale. Orange: warm-up requests (cold request clipped and labeled). Circles: outliers more than 3 scaled MADs from the run median. Dashed line: run median.</em></sub></p>

Runs `154450` and `154519` are flat: TTFT stays within a ~10 ms band and outliers are isolated
single-request spikes. Run `154418` shows **a regime shift, not noise**: between requests ~52 and ~92
(about 7.5 s), median TTFT rises from **127.8 ms to 144.7 ms** and prefill throughput drops from
**378 to 336 tok/s (−11 %)**, then both recover. No run drifts from start to end, so there is no sign of
thermal throttling over ~16 s.

GPU contention, memory contention, and frequency changes are possible causes. The benchmark
did not record system load or GPU frequency, so the cause and the effect of other processes
remain unknown.

### Latency Distribution

<div align="center">
<img src="figures/03_ttft_distribution.svg" width="850">
</div>
<p align="center"><sub><em>Figure 3: TTFT distribution of the 300 pooled reference requests, with p50, p95 and p99.</em></sub></p>

The distribution is tightly concentrated around 125 ms with a right tail between 138 and 167 ms. That
tail comes almost entirely from the `154418` episode, so the pooled p95 and p99 are driven by **a single
run**. With three runs, tail percentiles remain fragile.

### Where the Time Goes

<div align="center">
<img src="figures/04_latency_breakdown.svg" width="900">
</div>
<p align="center"><sub><em>Figure 4: Median latency breakdown over the reference runs. Overhead covers tokenization, the first sampling step and detokenization.</em></sub></p>

| Component | Median |
|---|---|
| Prefill (48 tokens, ~383 tok/s) | 125.6 ms |
| Overhead | 0.7 ms |
| Decode (1 step + EOS) | 33.8 ms |
| **E2E** | **~160 ms** |

<p align="center"><sub><em>Table 2: Median latency components.</em></sub></p>

Prefill accounts for more than 99% of median TTFT and about 79% of median end-to-end latency.
The model processes all 48 prompt tokens before emitting `billing`. Only the end-of-sequence
token and generation finalization remain after the label.

**Decode is suspiciously slow.** With ~2.3 GB of weights and ~150 GB/s of memory bandwidth, the floor is
about **15 ms per token**, yet one step costs ~33 ms. The gap probably includes end-of-generation
handling in `mlx-lm` (synchronization, detokenizer finalization), but this task generates too few tokens
to separate the two. [Output Length Scaling](../output-length-scaling/report.md) later showed that the
33 ms are one decode step (18.7 ms) plus a 14 ms fixed cost from mlx-lm's one-step-ahead pipelining.

### Run-to-Run Variance

<div align="center">
<img src="figures/05_run_comparison.svg" width="850">
</div>
<p align="center"><sub><em>Figure 5: TTFT per run (box: interquartile range, whiskers: min–max). Hatched: exploratory run, excluded from reference statistics.</em></sub></p>

Two of the three reference runs are nearly identical (p50 125.4–126.0 ms, CV ≈ 1 %). The third stands
out, which supports the conclusion that **variance comes from the environment rather than from the
model or the code**.

## Limitations

1. **Single session**: the three runs were launched back to back; this measures variance between
   processes, not between days or reboots.
2. **Uncontrolled environment**: a browser and a marimo server were open during the runs.
3. **Single 48-token prompt**: nothing is said about long prompts or long generations.
4. **No system telemetry** (CPU/GPU load, frequency, temperature): slowdown episodes cannot be
   attributed with certainty.
5. **In-process measurement**: no HTTP or serving overhead; these numbers are a lower bound on what a
   client would observe.

## How to Reproduce

```bash
uv sync
make bench      # repeat for each run; results land in runs/<timestamp>/
make figures    # regenerates figures/ (SVG + PNG) and figures/results.md
```

Run on AC power with low power mode off and as few applications open as possible. Only runs recorded
from a committed tree count as reference runs.

## Next Steps

| Experiment | Question |
|---|---|
| Runtime Stability, extra runs | Variance across sessions (after reboot, applications closed) |
| [Output Length Scaling](../output-length-scaling/report.md) | True per-token decode cost (TPOT / ITL) with long outputs (published) |
| [Concurrency Scaling](../../level-2-real-world-workloads/concurrency-scaling/README.md) | Latency and throughput under concurrency (`mlx_lm.server` + AIPerf) |
