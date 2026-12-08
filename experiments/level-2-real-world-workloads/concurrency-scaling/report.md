# Concurrency Scaling for Customer Support Ticket Routing

**Four in flight is the practical knee on this M3 Pro.** At sustained load, eight in flight raises useful throughput from 2.78 to 2.98 correct classifications per second while raising p95 decision time from 1.16 to 2.15 seconds.

## Setup

This experiment uses Qwen3‑4B‑4bit on a warm M3 Pro server. It fixes the boundary-definition classifier, prompt-cache size at zero, and batching limits at eight prompts and eight decode requests. The workload is the same 32 Bitext tickets in each condition. The shorter and longer groups each contain 16 cases. Three blocks change the order of tickets and load conditions.

The benchmark records the full time until the client can validate the category. It also measures the time to first generated text and the time until the SSE stream closes. The latter defines when a request slot can accept a replacement ticket. The HTTP single-request control uses the recorded in-process prediction and token count for each identical ticket. [Protocol](README.md) · [Routing workload](../ticket-classification/routing-boundaries.md)

## AIPerf and burst verification

AIPerf 0.14.0 sent the four pilot payloads within 0.63 ms and its exported records joined all four send timestamps to complete, parseable SSE outputs. The independent extractor uses the server's reported token counts. The initial pilot produced a discrepancy warning between client-estimated and API-reported output tokens. The extended cross-check enables server token counts.

The first run with the minimal HTTP client opened TCP connections after the barrier. With eight requests, some of the writes were spread across about one second, even though the threads had started together. The final run prepares sockets before each burst barrier. The client owns the barrier and waits for every SSE stream in a burst to finish before starting the next wave. AIPerf checks the sustained-load results independently. [Initial run and AIPerf exports](runs/20261208-184718/)

## Throughput and latency

The HTTP control reproduced all 32 in-process labels and prompt token counts. All 768 measured streams completed. Every condition has 96 observations and 75 correct routes, with zero invalid labels and no prediction changes relative to the single-request HTTP control. The longest verified eight-ticket burst send spread was 1.53 ms.

| Mode | In flight | Decision p50 (ms) | Decision p95 (ms) | First text p50 / p95 (ms) | Completed/s | Correct/s | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Burst | 1 | 381 | 425 | 340 / 365 | 2.59 | 2.03 | 7.38 |
| Burst | 2 | 632 | 664 | 592 / 598 | 3.16 | 2.47 | 8.98 |
| Burst | 4 | 1109 | 1145 | 1056 / 1071 | 3.55 | 2.78 | 10.10 |
| Burst | 8 | 2082 | 2130 | 2023 / 2055 | 3.80 | 2.97 | 10.80 |
| Sustained | 1 | 381 | 435 | 353 / 383 | 2.57 | 2.01 | 7.32 |
| Sustained | 2 | 638 | 1010 | 595 / 963 | 3.07 | 2.40 | 8.72 |
| Sustained | 4 | 1125 | 1163 | 1071 / 1105 | 3.55 | 2.78 | 10.11 |
| Sustained | 8 | 2092 | 2148 | 2026 / 2067 | 3.81 | 2.98 | 10.83 |

![p95 decision latency against correctly classified tickets per second](figures/latency-throughput.png)

*Numbers beside each point give the maximum number of requests in flight. Burst throughput excludes the idle time between waves.*

The sustained four-request blocks yield **2.75 to 2.80 correct/s**. The eight-request blocks yield **2.97 to 2.99 correct/s**. The pooled gain is about **7%**, while pooled p95 rises by **985 ms**. Burst p95 time to finish a wave rises from **1.15 to 2.15 s** between four and eight. The sustained eight-request result has more useful throughput in each block. This study reports p95 with 96 observations per condition. A p99 would depend on the slowest few records.

The AIPerf cross-check used the same 32 tickets at each level, with the server's reported token counts. It independently measured **2.80 correct/s and 1.16 s p95** at four in flight. At eight, it measured **2.55 correct/s and 3.45 s p95**. AIPerf uses its own connection and dispatch timing. The controlled client isolates synchronized sending and shows a smaller tail at eight. Both measurements show a large increase in p95 at eight for little additional useful throughput. [AIPerf at four](runs/20261208-184718/aiperf-c4.json) · [AIPerf at eight](runs/20261208-184718/aiperf-c8.json)

## Server-side observations

In separate instrumented bursts, the server admitted four and eight requests respectively. A decode step returned output events for all four or all eight requests in the corresponding burst, which confirms batching at those widths. The last admissions occurred about **9 ms** and **21 ms** after release. The first server step that returned decode events started about **1.03 s** and **1.99 s** after release. The longer prefill path dominates the difference in these two diagnostic waves. The probe records scheduler events, and it does not associate each admission with an HTTP request ID or measure GPU kernel time.

**Recommendation.** Start with four in flight for throughput-sensitive routing on this setup. Lower concurrency remains an option when the support team prioritizes latency. Keep the latency limit and the cost of misrouting explicit before choosing a service limit. Results apply to this fixed workload, one machine, no cross-request prefix reuse, and a local HTTP client.

[Audited metrics, including ticket-length bands](figures/analysis.json) · [Per-request traces](runs/20261208-185236/requests.jsonl) · [Server-side diagnostic events](runs/20261208-185236/diagnostic-events.jsonl)
