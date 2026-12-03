<div align="center">

Customer Support Inference
===========================
<h4>A benchmark harness to measure, compare and understand LLM inference systems, using customer support as a production-representative workload.</h4>

[![python](https://img.shields.io/badge/python-3.12-green)](https://www.python.org/downloads/release/python-3120/)
[![mlx](https://img.shields.io/badge/mlx-0.32.5-green)](https://github.com/ml-explore/mlx)
[![mlx-lm](https://img.shields.io/badge/mlx--lm-0.32.2-green)](https://github.com/ml-explore/mlx-lm)
[![model](https://img.shields.io/badge/model-Qwen3--4B%20INT4-blue)](https://huggingface.co/mlx-community/Qwen3-4B-4bit)
[![hardware](https://img.shields.io/badge/hardware-Apple%20M3%20Pro-lightgrey)](#)

[Reports](#reports)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;[Performance](#performance)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;[Getting Started](#getting-started)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;[Roadmap](#roadmap)

---
<div align="left">

## Latest News

* [12/03] **Output Length Scaling: Where Decode Time Goes in mlx-lm** — Baseline A's 33 ms after the first token is one decode step (18.7 ms) plus a 14 ms fixed cost from mlx-lm's one-step-ahead pipelining; decode scales at 18.9 ms per token.
[Read the report](experiments/inference-baseline/output-length-scaling/report.md)

* [12/03] **Baseline A: Single-Request Latency Stability on Apple M3 Pro** — TTFT of 128 ms with a CV of ~1 % under good conditions; cold start costs 3.7×.
[Read the report](experiments/inference-baseline/baseline-a/report.md)

## Overview

This repository is **not** a chatbot. It is an experimental environment for inference performance:
every experiment has a written protocol, raw per-request data, captured environment (hardware, OS,
library versions, model revision, git commit) and a report with reproducible figures.

Customer support is the workload because it is representative of production traffic: short prompts,
short to medium outputs, and strict latency expectations.

## Performance

**Baseline A** — Qwen3-4B INT4 · MLX · Apple M3 Pro · concurrency 1 · 48-token prompt

| Metric | Value |
|---|---|
| TTFT p50 | **128.0 ms ± 3.9 ms** (3 runs) |
| TTFT p95 / p99 (300 requests) | 146.5 / 153.1 ms |
| E2E p50 | ~160 ms |
| Cold start (1st request) | 429–497 ms (≈ 3.7×) |
| Prefill share of TTFT | > 99 % |
| Prefill share of end-to-end latency | ~79 % |
| Accuracy | 100 % |
| Peak memory | 2.54 GB |

Two of three reference runs had a TTFT coefficient of variation of 1.1–1.3%. The third had a
temporary slowdown of unknown cause. After model load, one warm-up request brought TTFT down
to 125–139 ms for the next request.

<div align="center">
<img src="experiments/inference-baseline/baseline-a/figures/04_latency_breakdown.svg" width="900">
</div>
<p align="center"><sub><em>Figure 1: Median latency breakdown of a single classification request. TTFT is almost entirely prefill; one decode step plus end-of-sequence handling costs 33.8 ms.</em></sub></p>

## Reports

| Experiment | Question | Status |
|---|---|---|
| [Baseline A](experiments/inference-baseline/baseline-a/report.md) | How stable is single-request latency? | Published |
| [Output Length Scaling](experiments/inference-baseline/output-length-scaling/report.md) | Does decode time come from per-token compute or fixed engine costs? | Published |
| [Baseline B](experiments/inference-baseline/baseline-b/README.md) | How do latency and throughput scale with concurrency? | Planned |

## Getting Started

```bash
uv sync          # install dependencies (Python 3.12)
make bench       # run Baseline A once → experiments/inference-baseline/baseline-a/runs/<timestamp>/
make figures     # regenerate figures (SVG + PNG) and the results table
make viz         # interactive exploration with marimo (open in Safari or Chrome)
```

## Repository Layout

```
customer-support-inference/
├── src/customer_support_inference/
│   ├── backends/mlx_backend.py     # Instrumented MLX backend
│   └── benchmarks/baseline_a.py    # Baseline A runner
├── analysis/
│   ├── explorer.py                 # Interactive marimo notebook
│   └── figures_baseline_a.py       # Figure and table generation
└── experiments/inference-baseline/
    ├── baseline-a/                 # README (protocol), report, figures/, runs/
    ├── output-length-scaling/
    └── baseline-b/
```

## Roadmap

- [x] Instrumented in-process MLX backend
- [x] Baseline A: single-request latency stability
- [x] Output Length Scaling: per-token compute vs fixed engine costs
- [ ] TTFT under pipelining: explain the 16 ms TTFT gap
- [ ] Long-context decode: TPOT and KV cache growth from 2K to 32K tokens
- [ ] Baseline B: concurrency sweep with `mlx_lm.server` + AIPerf
- [ ] System telemetry (CPU/GPU load, frequency, temperature) in run metadata
- [ ] Additional backends (llama.cpp, vLLM)
