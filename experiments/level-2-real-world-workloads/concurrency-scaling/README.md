# Concurrency Scaling — Latency and throughput under concurrency

> Level 2 · Real-World Workloads · formerly "Baseline B"

> Status: **planned**

## Question

How do TTFT, latency and throughput change when several requests arrive at the same time?

## Planned protocol

| Variable | Setting |
|---|---|
| Server | `mlx_lm.server` (OpenAI-compatible API, streaming) |
| Load client | [AIPerf](https://github.com/ai-dynamo/aiperf) |
| Concurrency | 1, 2, 4, 8 |
| Workload | Labeled support tickets, varied lengths |
| Metrics | TTFT, ITL, E2E (p50/p95/p99), requests/s, tokens/s, accuracy |

Concurrency 1 also measures the **HTTP overhead** compared with Runtime Stability's in-process numbers.
