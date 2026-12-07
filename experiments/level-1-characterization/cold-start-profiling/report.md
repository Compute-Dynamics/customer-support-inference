# Cold Start Profiling on M3 Pro

**One 48-token warm-up brings the first ticket within about 1 ms of steady-state response time on average, even when the ticket uses a 512-token prompt.**

Compute Dynamics · December 7, 2026 · Qwen3-4B-4bit · MLX-LM 0.32.2

## Key results

A fresh process takes a median **1.34 s** to produce its first token for the reference ticket. **88%** of that time passes before the request enters generation. One short warm-up costs **198 ms** and cuts the first request's time to first token from **163 to 125 ms** at 48 input tokens and from **806 to 763 ms** at 512.

![Startup durations and warm-up penalties](figures/cold-start.png)

*Figure 1. Left: median component durations with no warm-up. Right: mean first-request penalties and 95% bootstrap intervals. The shaded region is the ±10 ms equivalence margin.*

[Vector figure](figures/cold-start.svg) · [Protocol and reproduction](README.md) · [Confirmation results](runs/20261207-192905-895449/summary.json)

## Key concepts

| Concept | Meaning in this experiment |
| --- | --- |
| Cold start | A new Python process starts with model weights already on disk. macOS and Metal caches can persist between processes. |
| Time to first token (TTFT) | Time from the engine’s generation timer to its first output token. Launch-to-first-token also includes imports, model loading, and any warm-up. |
| Warm-up | A real inference request run before serving the measured ticket. It moves some first-use work ahead of the first ticket and adds time to startup. |
| Prefill and KV cache | Prefill processes the input tokens and stores attention keys and values for decoding. A longer input can have a higher steady-state TTFT even when warm-up transfers. |
| First-request penalty | The first measured TTFT minus the median of five later TTFTs for the same prompt in the same process. |

## Benchmark setup

The engine runs one ticket at a time on an M3 Pro with 18 GiB of unified memory, macOS 26.3, and MLX 0.32.5. The machine runs on battery with Low Power Mode off. The rendered 48-token reference prompt matches [Runtime Stability](../runtime-stability/report.md) byte for byte. The 512-token variants add system context. All measured prompts return `billing` in two tokens.

Three pilot blocks set the confirmation count to the preset cap. The 21 confirmation blocks cover seven conditions and 147 fresh processes. Each condition occupies each position three times. The analysis uses 95% bootstrap intervals and a ±10 ms margin fixed before confirmation. The margin applies to the mean penalty.

## Imports and loading dominate startup

| Stage | Median (ms) | Range (ms) |
| --- | ---: | ---: |
| Process launch to first Python marker | 18.2 | 16.3 to 26.0 |
| First marker to `MLXBackend.load` | 707.1 | 679.6 to 1,010.2 |
| Load model and materialize parameters | 451.5 | 446.1 to 498.0 |
| Load complete to generation entry | 0.20 | 0.18 to 0.22 |
| Generation entry to first token | 161.8 | 158.3 to 171.9 |
| **Process launch to first token** | **1,339.9** | **1,303.9 to 1,700.5** |

The table covers the 21 launches with no warm-up and a 48-token target. Each row has its own median. The audit reconstructs each process timeline from monotonic timestamps and checks that the intervals sum to the measured total. [Startup audit](runs/20261207-192905-895449/audit.json)

## One short warm-up covers both tested lengths

| Warm-up | Measured prompt | Mean TTFT (ms) | Mean penalty [95% CI] (ms) | Mean warm-up cost (ms) |
| --- | --- | ---: | ---: | ---: |
| None | Reference, 48 tokens | 163.2 | +38.6 [37.3, 40.0] | 0 |
| One short | Reference, 48 tokens | 125.2 | +1.2 [1.0, 1.4] | 198 |
| Three short | Reference, 48 tokens | 124.5 | +0.5 [0.2, 0.9] | 515 |
| One short | Different ticket, 48 tokens | 125.5 | +1.1 [0.7, 1.4] | 198 |
| One short | First 512-token prompt | 763.5 | +0.8 [−0.2, 1.7] | 198 |
| One long | Different prompt, 512 tokens | 763.9 | +1.5 [0.3, 2.8] | 834 |
| None | First 512-token prompt | 805.6 | +42.8 [39.2, 48.3] | 0 |

Three short warm-ups save another 0.7 ms of first-request penalty and add 317 ms of preparation. At 512 tokens, a short warm-up costs about 636 ms less than a long one. The paired penalty difference is −0.7 ms [−2.7, +1.2].

Use a short warm-up if the process can start before traffic arrives. When a ticket is already waiting, serving it immediately produces its first token sooner in this experiment. A short warm-up adds 249 ms [196, 307] from launch to the first served token at 48 input tokens and 125 ms [76, 164] at 512.

## Memory setup accounts for part of the first-request penalty

Instruments records two requests in one fresh process. Before the first token, it shows 80.6 ms of memory-wiring intervals and 23 Metal compiler intervals with 1.44 ms of combined coverage. Neither event family appears in the second request's TTFT window. Event families can overlap, and the profiling run has its own timing. The confirmation runs execute without Instruments.

A separate host trace shows 17.6 ms in `maybe_set_recommended_wired_limit()` on request one and 0.17 ms on request two. The first `mx.eval` of the KV cache takes 118.9 ms and 95.6 ms. That host interval can cover several GPU operations.

Across eight pairs without a profiler, moving the wired-memory settings call ahead of the request adds 20.8 ms [17.7, 23.6] before generation and reduces TTFT by 21.9 ms [19.2, 24.6]. Launch-to-first-token changes by −0.9 ms [−9.1, +8.5]. The intervention shows which work moves. The remaining prefill difference has several possible contributors.

[Metal event summary](runs/20261207-194206-334731/trace/trace-analysis.json) · [Host trace](runs/20261207-194203-408526/trace/host_trace.json) · [Paired intervention](runs/20261207-194119-824454/summary.json)

## How the method compares with published studies

| Study | What the authors measure | What the comparison clarifies |
| --- | --- | --- |
| ServerlessLLM | Section 7.2 measures reads from 20 copies per checkpoint, clears page and inode caches after copying, and randomizes checkpoint access. | Both studies repeat starts and control order. ServerlessLLM deliberately resets the storage cache to measure checkpoint loading. The MLX campaign leaves macOS caches in place and measures a new process with a local checkpoint. [Paper](https://arxiv.org/html/2401.14351#S7.SS2) |
| Cairn | Section 3.1 breaks a vLLM worker cold start into stages with weights on NVMe and page caches cleared. The system moves recurring setup into warm containers and shares prepared artifacts. | Both studies attribute time to startup stages and test moving a setup cost earlier. Cairn studies worker readiness across servers. The MLX intervention measures whether the change also saves time from local process launch to the served token. [Paper](https://arxiv.org/html/2611.16180#S3.SS1) |
| HydraServe | The cold-start TTFT model includes runtime initialization, model fetching and loading, and prefill. The worker overlaps some of these stages. | HydraServe's TTFT includes startup costs that the MLX report puts under launch-to-first-token. Compare timestamps and stage boundaries before comparing either metric. [Paper](https://arxiv.org/html/2502.15524) |

These papers inform the choice of timing boundaries, cache controls, and paired comparisons. Their cloud results cover different hardware, storage, and user traffic.

## Interpretation and limits

The results cover one model, one machine, concurrency one, and two prompt lengths. Metal cache sampling began during confirmation. File sizes stayed stable while some Python Metal cache modification times changed. The reported intervals describe uncertainty in average effects for this workload. They do not measure tail latency under production load.
