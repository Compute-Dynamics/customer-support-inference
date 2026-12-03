# customer-support-inference

A **benchmark harness** to measure, compare and understand the performance of LLM inference systems.

Customer support is the **experimental workload**: it is representative of a production use case
(short prompts, short to medium outputs, latency-sensitive). This repository does not build a chatbot.

## Key results

**Baseline A** — Qwen3-4B INT4, MLX, Apple M3 Pro, one request at a time ([report](experiments/inference-baseline/baseline-a/report.md))

| Metric | Value |
|---|---|
| TTFT p50 | **128.0 ms ± 3.9 ms** (3 runs) |
| TTFT p95 / p99 (300 requests) | 146.5 / 153.1 ms |
| E2E p50 | ~160 ms |
| Cold start | 429–497 ms (≈ 3.7×), gone from the 2nd request |
| Prefill share of TTFT | > 99 % |
| Accuracy (classification) | 100 % |
| Peak memory | 2.54 GB |

![Breakdown](experiments/inference-baseline/baseline-a/figures/04_latency_breakdown.png)

## Progress

| Step | Question | Status |
|---|---|---|
| [Baseline A](experiments/inference-baseline/baseline-a/) | Single-request latency stability | ✅ Done |
| [Baseline A′](experiments/inference-baseline/baseline-a-prime/) | True decode cost (TPOT / ITL) | Planned |
| [Baseline B](experiments/inference-baseline/baseline-b/) | Latency and throughput under concurrency | Planned |

## Layout

```
customer-support-inference/
├── README.md                       # Overview and key results
├── Makefile                        # make bench / make figures / make viz
├── src/customer_support_inference/
│   ├── backends/mlx_backend.py     # Instrumented MLX backend
│   └── benchmarks/baseline_a.py    # Baseline A runner
├── analysis/
│   ├── explorer.py                 # Interactive marimo notebook
│   └── figures_baseline_a.py       # Figure and table generation
└── experiments/inference-baseline/
    ├── baseline-a/
    │   ├── README.md               # Experimental protocol
    │   ├── report.md               # Analysis
    │   ├── figures/                # Publication figures (generated)
    │   └── runs/                   # Raw data
    ├── baseline-a-prime/
    └── baseline-b/
```

## Getting started

```bash
uv sync          # dependencies (Python 3.12)
make bench       # run Baseline A once
make figures     # regenerate figures and the results table
make viz         # interactive exploration (marimo; open in Safari or Chrome)
```
