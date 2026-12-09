<p align="center">
  <img src="docs/assets/compute-dynamics-logo.png" width="160" alt="Compute Dynamics logo: orange mark on a black background">
</p>

[![Python](https://img.shields.io/badge/python-3.12-green)](https://www.python.org/downloads/release/python-3120/)
[![MLX](https://img.shields.io/badge/mlx-0.32.5-green)](https://github.com/ml-explore/mlx)
[![mlx-lm](https://img.shields.io/badge/mlx--lm-0.32.2-green)](https://github.com/ml-explore/mlx-lm)
[![Model: Qwen3-4B INT4](https://img.shields.io/badge/model-Qwen3--4B%20INT4-blue)](https://huggingface.co/mlx-community/Qwen3-4B-4bit)
![Hardware: Apple M3 Pro](https://img.shields.io/badge/hardware-Apple%20M3%20Pro-lightgrey)

| **[Request walkthrough](#follow-one-request)** | **[Benchmark results](#read-the-result)** | **[Getting started](#run-your-first-benchmark)** | **[Research plan](#research-plan)** | **[Roadmap](ROADMAP.md)** |
| --- | --- | --- | --- | --- |

# Customer Support Inference

**Benchmarks for understanding LLM inference performance on Apple Silicon.** Customer support tickets provide workloads for measuring prompt processing, response generation, and end-to-end latency.

## Follow one request

Runtime Stability sends the same support ticket to the loaded model, one request at a time. The customer says they were charged twice. The prompt asks the model to pick one of five categories, and the expected answer is `billing`.

1. **Process the prompt.** The backend starts its clock when the benchmark calls `generate()`. During **prefill**, the model processes the 48 prompt tokens. The backend records prompt processing time in `prefill_ms`.
2. **Yield the first token.** The model starts its answer with `billing`. **Time to first token (TTFT)** is the time from the call to that first streamed token. It includes tokenization, prefill, and the work needed to produce and yield the first token. The backend records it in `ttft_ms`.
3. **Finish generation.** The model yields the end-of-sequence token, and the backend finishes the call. **End-to-end latency (E2E)** runs from the call until generation returns. The backend records it in `e2e_ms`. The benchmark calls the interval after the first token **decode time** (`decode_ms = e2e_ms - ttft_ms`). That interval includes both the remaining token generation and the work done after the last token.

The first measured request in the example run yielded `billing` after **127.6 ms** and finished after **161.6 ms**. About **34.0 ms** elapsed after the first token. You can trace those numbers in the row with `"phase": "measured"` and `"index": 0`. [Raw request records][example-requests] · [Metric definitions](src/customer_support_inference/core/records.py) · [MLX backend](src/customer_support_inference/backends/mlx_backend.py)

## Read the result

In run `20261203-154450`, **median TTFT was 126.0 ms** and **median E2E latency was 158.9 ms**. The median (p50) is the middle of the measured values. Both medians use 100 requests after three warm-up requests. The first request after model load took **497.5 ms** to yield its first token. Keeping warm-up separate shows how much the first request can differ from later ones. [Run summary][example-summary] · [Runtime Stability report][stability-report]

The run used Qwen3-4B with 4-bit quantization on an Apple M3 Pro connected to AC power. It ran through MLX in the benchmark process with one request at a time. The result describes that setup and one repeated ticket. [Run configuration][example-config] · [Recorded environment][example-env]

## Run your first benchmark

On an Apple Silicon Mac with Metal access and `uv` installed, run these commands from the repository root. The project selects Python 3.12. The first run may download the model if it is missing from the local cache.

```bash
uv sync
make bench
```

`make bench` runs Runtime Stability with three warm-up requests and 100 measured requests. It prints a `Results:` path under `experiments/level-1-characterization/runtime-stability/runs/`. Open `summary.json` there and look for `stats.ttft_ms.p50` to find your median TTFT. [Makefile](Makefile) · [Runtime Stability protocol](experiments/level-1-characterization/runtime-stability/README.md)

Each run saves four files. The links point to the example run used above.

| Artifact | What to look for |
| --- | --- |
| [`requests.jsonl`][example-requests] | One row per request, including the output, timings, and whether it was a warm-up or a measured request. |
| [`summary.json`][example-summary] | Latency statistics for measured requests and separate warm-up timings. |
| [`config.json`][example-config] | The rendered prompt, expected answer, and benchmark settings. |
| [`env.json`][example-env] | Hardware, power source, library versions, model revision, and Git commit. |

Use `make bench-length` for the output-length sweep and `make bench-ablation` for the pipelining comparison. Use `make figures` to regenerate the Runtime Stability, Output Length Scaling, and Pipelining Ablation figures. `make viz` opens the interactive explorer, and `make test` runs the tests.

## Research plan

The first level characterizes inference on one machine. The second uses customer-support workloads to test how those properties matter in practice. The third focuses on improving performance on the same hardware. [Experiment directories](experiments/) · [Roadmap](ROADMAP.md)

| Level | Experiment | Question |
| --- | --- | --- |
| 1. Characterization | [Runtime Stability][stability-report] | How much does latency vary when the same request runs repeatedly? |
| 1. Characterization | [Output Length Scaling](experiments/level-1-characterization/output-length-scaling/report.md) | How much decode time grows with each output token, and how much is a fixed cost? |
| 1. Characterization | [Pipelining Ablation](experiments/level-1-characterization/pipelining-ablation/report.md) | Does changing when mlx-lm runs ahead remove the fixed cost at the output token limit? |
| 1. Characterization | [Input Length Scaling](experiments/level-1-characterization/input-length-scaling/report.md) | How does prefill time change as prompts get longer? |
| 1. Characterization | [Cold Start Profiling](experiments/level-1-characterization/cold-start-profiling/report.md) | Which parts of the first request take longer? |
| 1. Characterization | [Memory Scaling](experiments/level-1-characterization/memory-scaling/report.md) | How does memory use change as sequence length grows? |
| 2. Customer-support workloads | [Ticket Routing](experiments/level-2-real-world-workloads/ticket-classification/report.md) | How quickly and accurately can the model route varied support tickets? |
| 2. Customer-support workloads | [Concurrency Scaling](experiments/level-2-real-world-workloads/concurrency-scaling/README.md) | How do latency and throughput change when requests arrive together? |

The experiment reports contain the detailed results and figures. The Python benchmark runners live in [the benchmarks directory](src/customer_support_inference/benchmarks/), and the scripts that produce the figures live in [the analysis directory](analysis/).

[stability-report]: experiments/level-1-characterization/runtime-stability/report.md
[example-requests]: experiments/level-1-characterization/runtime-stability/runs/20261203-154450/requests.jsonl
[example-summary]: experiments/level-1-characterization/runtime-stability/runs/20261203-154450/summary.json
[example-config]: experiments/level-1-characterization/runtime-stability/runs/20261203-154450/config.json
[example-env]: experiments/level-1-characterization/runtime-stability/runs/20261203-154450/env.json
