# Input Length Scaling on M3 Pro

Compute Dynamics · December 4, 2026 · Qwen3-4B-4bit · MLX-LM 0.32.2

## Key results

Median time to first token (TTFT) grows from **126 ms at 46 input tokens** to **15.09 s at 8,192**. Prefill throughput stays near **700 tokens/s between 256 and 1,024 tokens**, then falls. **4,096 to 8,192** is the first doubling to exceed the **2.2×** threshold in both sessions. At 46 tokens, processing the prompt in one model call saves **11.01 ms** with the same first output token.

<div align="center">
<img src="figures/scaling.png" width="950" alt="Six plots comparing latency, prefill, throughput, memory, and decoding across the two sessions">
</div>
<p align="center"><sub><em>Figure 1. Medians by prompt length in the primary run (8 blocks) and replication (5 blocks). The horizontal axis is logarithmic. The dotted line marks 2,049 tokens, the last point before the default 2,048-token block size requires an additional block.</em></sub></p>

[Vector figure](figures/scaling.svg) · [Analysis and confidence intervals](figures/analysis.json) · [Protocol and reproduction](README.md)

## Contents

- [Setup and pilot](#benchmark-setup)
- [Primary run](#primary-run)
- [46-token ablation](#46-token-ablation)
- [Block boundary test](#block-boundary-test)
- [Replication](#replication)
- [GPU profile](#gpu-profile)
- [Interpretation and limits](#interpretation-and-limits)

## Benchmark setup

Run one drafting request at a time with Qwen3-4B-4bit, MLX 0.32.5, and MLX-LM 0.32.2 on an M3 Pro with 18 GiB of memory on AC power. Each request in the scaling sweep generates exactly 32 output tokens. The input combines a reference support ticket with repeated filler. The results describe local engine latency for this configuration.

## Pilot

Five blocks cover four lengths and four measurement variants. All 32 output IDs match in the 60 comparisons between the variants and the standard text path.

| L | Tokenization only (ms) | Pretokenized TTFT Δ (ms) | Callback TTFT Δ (ms) | Synchronized probe TTFT Δ (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 46 | 0.14 | −2.05 | −1.93 | −1.51 |
| 512 | 0.65 | −3.20 | −1.89 | −0.39 |
| 2,049 | 2.25 | −0.33 | +6.12 | +2.25 |
| 2,050 | 3.75 | −5.59 | −3.90 | −3.36 |

Each delta is a difference of medians relative to the standard text path. The paired bootstrap interval for the callback TTFT ratio stays within ±1.4% at the longer pilot lengths. At 46 tokens, the interval spans −7.7% to +8.3%. Both 46-token ablation variants therefore use timers without callbacks. The primary sweep uses the callback on the text path. The synchronized probe places the end of the final forward pass about 24 to 38 ms after callback L−1, depending on prompt length. That interval includes the transition to the final forward pass and the probe synchronization.

The initial pass at 8,192 tokens confirmed that the model fit in memory. The warm-up log is available separately.

[Pilot requests](runs/20261204-111007/requests.jsonl) · [Interrupted initial pass](runs/20261204-110829/requests.jsonl)

## Primary run

Eight randomized blocks yield 80 measured requests, each with 32 output tokens. Prefill throughput counts the L−1 tokens covered by the callbacks. The table reports medians.

| L (tokens) | TTFT (ms) | Prefill L−1 (ms) | Throughput (tok/s) | Decode (ms/token) | Peak MLX (GB) | Allocated KV (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 46 | 126.1 | 96.2 | 468 | 19.60 | 2.53 | 37.7 |
| 128 | 219.9 | 188.6 | 673 | 19.68 | 2.68 | 37.7 |
| 256 | 402.3 | 366.7 | 695 | 19.82 | 2.85 | 75.5 |
| 512 | 765.3 | 727.3 | 703 | 20.09 | 2.99 | 113.2 |
| 1,024 | 1513.9 | 1472.9 | 695 | 21.09 | 3.12 | 188.7 |
| 2,048 | 3099.1 | 3053.4 | 670 | 22.22 | 3.30 | 339.7 |
| 2,049 | 3093.0 | 3043.3 | 673 | 22.23 | 3.37 | 339.7 |
| 2,050 | 3113.3 | 3078.2 | 666 | 22.24 | 3.37 | 339.7 |
| 4,096 | 6629.9 | 6568.3 | 623 | 24.80 | 3.67 | 641.7 |
| 8,192 | 15089.7 | 14998.0 | 546 | 29.53 | 4.12 | 1245.7 |

| Input doubling | TTFT ratio [95% CI] | Prefill L−1 ratio [95% CI] |
| --- | ---: | ---: |
| 128 → 256 | 1.830 [1.813–1.859] | 1.945 [1.938–1.963] |
| 256 → 512 | 1.902 [1.883–1.910] | 1.983 [1.967–1.984] |
| 512 → 1,024 | 1.978 [1.972–1.984] | 2.025 [2.024–2.027] |
| 1,024 → 2,048 | 2.047 [2.044–2.048] | 2.073 [2.071–2.074] |
| 2,048 → 4,096 | 2.139 [2.138–2.144] | 2.151 [2.150–2.155] |
| 4,096 → 8,192 | 2.276 [2.275–2.278] | 2.283 [2.283–2.285] |

Each ratio is a ratio of medians. The 95% bootstrap intervals resample paired blocks and describe variability within this session.

At 8,192 tokens, median callback intervals are 3.04 s for the first 2,048-token block, then 3.53 s and 3.98 s for the next two blocks of the same size. The final block of 2,047 tokens takes 4.45 s. Block time grows within a request as context accumulates.

Throughput reaches 695–703 tokens/s at 256 to 1,024 tokens, then falls to 623 at 4,096 and 546 at 8,192. The affine TTFT fit has errors of −27%, +13%, and +12% at the held-out lengths of 256, 1,024, and 4,096. Its intercept is about −180 ms and reflects the curvature of these measurements. At 46 tokens, the median TTFT outside the L−1 prefill window is about 30 ms. The remainder includes the final prompt token and the production of the first output token.

[Configuration](runs/20261204-111457/config.json) · [Environment](runs/20261204-111457/env.json) · [Raw requests](runs/20261204-111457/requests.jsonl)

## 46-token ablation

Both variants use the *Pipelining Ablation* patch and generate one output token. One variant runs the first 45 prompt tokens and the final token in separate model calls. The other processes all 46 in one call. Median TTFT falls from **119.72 to 108.71 ms**, a reduction of **11.01 ms** (95% bootstrap interval for the reduction from 10.64 to 11.16 ms). Output IDs match in all eight blocks. The effect matches the magnitude of the 10.7 ms gap left open by the earlier comparison.

[Ablation requests](runs/20261204-112151/requests.jsonl) · [Earlier TTFT result](../pipelining-ablation/report.md#ttft-the-open-question-is-only-partly-explained)

## Block boundary test

With 2,048-token blocks, TTFT rises by **20.3 ms** from 2,049 to 2,050 tokens (95% CI +14.8 to +27.1 ms). The first 2,048 tokens take about 3.04 s at both lengths. At 2,050 tokens, a one-token block adds an interval of about 35 ms to the trace. The time between the end of prefill and the first output token also changes.

The first comparison used 1,024-token blocks, which share the 2,049-to-2,050 boundary because 2,048 is a multiple of 1,024. The follow-up crosses two distinct boundaries.

| Block size | TTFT Δ at 1,537 → 1,538 (ms) [95% CI] | TTFT Δ at 2,049 → 2,050 (ms) [95% CI] |
| ---: | ---: | ---: |
| 1,536 | +21.6 [+19.1 to +44.9] | +42.6 [−20.0 to +44.5] |
| 2,048 | +37.5 [+31.1 to +60.1] | +24.2 [+4.8 to +52.7] |

TTFT rises from 1,537 to 1,538 even at a block size of 2,048, where the block count stays constant. The extra block at 2,050 changes the work scheduled by the engine. The remaining effect of token length or kernel shape is unresolved. Both variants produce the same 32 output IDs at the other lengths in the crossed test. At 2,050, the first 28 IDs match before the sequences diverge.

[First comparison](runs/20261204-112151/requests.jsonl) · [Crossed test](runs/20261204-112608/requests.jsonl)

## Replication

A new process reloads the same model and completes five blocks in a new order (seed 19). All 50 measured requests complete. The throughput decline is visible by 1,024 tokens in both sessions (703 to 695 tokens/s in the primary run and 696 to 686 in the replication). **4,096 to 8,192** is the first doubling to cross the predefined 2.2× threshold.

| 4,096 → 8,192 | Primary run | Replication |
| --- | ---: | ---: |
| TTFT ratio [95% CI] | 2.276 [2.275–2.278] | 2.289 [2.277–2.304] |
| Prefill L−1 ratio [95% CI] | 2.283 [2.283–2.285] | 2.293 [2.284–2.314] |
| Final throughput (tok/s) | 546 | 544 |
| Final decode interval (ms) | 29.53 | 28.20 |

The 2,049-to-2,050 TTFT increase also repeats at **+25.4 ms** (95% CI +20.6 to +32.7 ms). The 2.2× threshold applies to the cost of doubling the input. An acceptable TTFT and a maximum served length depend on the product. The benchmark covers up to 8,192 input tokens.

[Replication requests](runs/20261204-112934/requests.jsonl) · [Comparison figure](figures/scaling.svg)

## GPU profile

A Metal System Trace attaches to the running Python process. The analysis filters active Metal `Compute` intervals by benchmark PID, aligns them to the callbacks, and merges overlaps.

| Input tokens | Prefill L−1 window | GPU compute interval coverage | Fraction |
| ---: | ---: | ---: | ---: |
| 512 | 736.93 ms | 729.94 ms | 99.05% |
| 8,192 | 15,030.04 ms | 14,984.61 ms | 99.70% |

GPU compute commands cover almost the entire prefill window at both sizes. Gaps between CPU submissions account for little of the measured increase. An active command can spend time waiting on memory. The profile establishes activity coverage and leaves the relative contributions of attention, other kernels, and memory bandwidth unresolved.

The published artifacts contain benchmark measurements and GPU intervals filtered to the Python process. The full counter export was stopped due to its size.

[Profiled requests](profile/requests.jsonl) · [GPU intervals](profile/gpu-compute-intervals.csv) · [GPU summary](profile/gpu-summary.json) · [Analysis script](profile/summarize.py)

## Interpretation and limits

- **TTFT.** Time from submitting text to receiving the first response. The timer includes tokenization, runtime setup, the final prompt forward pass, sampling, and delivery of the first output token. The MLX-LM timer derived from `prompt_tps` ends inside that window, after the next step is submitted.
- **Prefill.** Callbacks observe block completion after MLX evaluates the KV state. The interval from callback 0 to L−1 covers the first L−1 tokens and transitions between blocks. The synchronized pilot probe stops at the final prompt token's logits.
- **Scaling and throughput.** For a fixed architecture, projections and MLPs perform work proportional to L. Dense causal attention has L(L+1)/2 position pairs per head. Kernel shapes, cache effects, and runtime costs all affect latency. Sarathi-Serve Figure 4 shows that linear layers can dominate prefill time on a different platform. [Sarathi-Serve, §3.1](https://arxiv.org/html/2403.02310v3#S3.S1)
- **Memory and decoding.** Each context token adds keys and values. With 36 layers, 8 KV heads, a head dimension of 128, and 2 bytes per value, logical KV storage is `2 × 36 × 8 × 128 × 2 = 147,456 bytes` per token. Weights use 4-bit quantization and the KV cache uses 16-bit values. The measured allocation includes reserved slots and generated tokens. Each decode step attends to the longer context, which is consistent with the increase in inter-token time. Bandwidth attribution requires hardware counters.
- **Chunking.** The engine reserves the final prompt token to produce logits and processes the first L−1 tokens in blocks. With block size S, `L = S + 1` fills one block exactly and `L = S + 2` adds a one-token block. DistServe discusses the potential cost of rereading KV across blocks. This ablation tests the mechanism in single-request MLX execution. [DistServe, §2.3](https://arxiv.org/html/2401.09670v3#S2.S3)

[Protocol and reproduction commands](README.md)
