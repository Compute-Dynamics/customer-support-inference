# Output Length Scaling: Where Decode Time Goes in mlx-lm

By the Compute Dynamics team · 2026-12-03 · commit `8096684` · run `20261203-161420`

## Table of Contents
- [Output Length Scaling: Where Decode Time Goes in mlx-lm](#output-length-scaling-where-decode-time-goes-in-mlx-lm)
  - [Table of Contents](#table-of-contents)
  - [TL;DR](#tldr)
  - [Introduction](#introduction)
  - [Mechanism](#mechanism)
  - [Setup](#setup)
  - [Evaluation](#evaluation)
    - [Hypotheses](#hypotheses)
    - [Decode Time Is Linear in N](#decode-time-is-linear-in-n)
    - [The Fixed Cost Is the Pipelined Step](#the-fixed-cost-is-the-pipelined-step)
    - [Explaining Runtime Stability's 33 ms](#explaining-runtime-stabilitys-33-ms)
    - [Per-Token Cost](#per-token-cost)
    - [KV Cache Growth](#kv-cache-growth)
    - [When Does Pipelining Pay Off?](#when-does-pipelining-pay-off)
  - [Open Question: TTFT Is 16 ms Higher With Pipelining](#open-question-ttft-is-16-ms-higher-with-pipelining)
  - [Limitations](#limitations)
  - [How to Reproduce](#how-to-reproduce)
  - [Next Steps](#next-steps)

## TL;DR

- **Answer to the question**: Runtime Stability's ~33 ms after the first token is **one decode step (18.7 ms)
  plus a fixed end-of-generation cost (14.1 ms)**. Measured at N = 2: 32.6 ms.
- **The fixed cost is caused by mlx-lm's pipelining.** The engine launches the next decode step before
  returning the current token; when generation stops, it still waits for that unused step. Removing
  pipelining (sync control) brings the fixed cost from **14.0 ms to 0.3 ms**.
- **Decode time is linear in N** for both engines (R² > 0.998):
  `decode = 14.0 ms + (N − 1) × 18.88 ms` with mlx-lm.
- **Per-token cost is 18.9 ms**, close to the memory-bandwidth floor, and grows only ~0.5 ms over 512
  tokens of context. Pipelining saves **1.1 ms per token**.
- **Pipelining is a trade-off**: it costs 14 ms once and saves 1.1 ms per token, so it only pays off
  beyond ~13 generated tokens (decode only). For our 2-token classification workload it adds
  **12.5 ms (+62 %) to decode time**.
- **Side finding**: ITL spikes by ~4 ms each time the context crosses a multiple of 256 tokens, when
  the KV cache is reallocated.

## Introduction

[Runtime Stability](../runtime-stability/report.md) found that a classification request spends ~33 ms after its first
token, although it only generates one more token (end-of-sequence). With ~2.3 GB of weights and
~150 GB/s of memory bandwidth, one decode step should take ~15–20 ms. This experiment asks whether that
time comes from **per-token computation** or from **fixed costs of the inference engine**, by varying the
number of generated tokens N and fitting `decode(N) = fixed + (N − 1) × TPOT`.

## Mechanism

Reading `mlx_lm.generate.generate_step` (mlx-lm 0.32.2) shows a one-step-ahead pipeline:

```python
while True:
    if n != max_tokens:
        next_y, next_logprobs = _step(y)        # build and launch step n+1
        mx.async_eval(next_y, next_logprobs)
    ...
    yield y.item(), logprobs                   # then return token n
```

When `stream_generate` stops (end-of-sequence or `max_tokens`), step *n + 1* is already in flight and its
result is discarded. On exit, the `wired_limit` context manager calls `mx.synchronize()`, which **waits
for that wasted step**. This predicts a constant cost at the end of every request, independent of N, and
absent from an engine that evaluates each step before building the next.

## Setup

| Item | Setting |
|---|---|
| Model | `mlx-community/Qwen3-4B-4bit` (INT4), revision `4dcb3d1` |
| Hardware | Apple M3 Pro, 18 GB, macOS 26.3, **battery power** (see Limitations) |
| Prompt | Draft a reply to Runtime Stability's customer ticket (46 prompt tokens), thinking disabled |
| Output length N | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 tokens, exact (end-of-sequence masked) |
| Engines | `pipelined`: mlx-lm `stream_generate`. `sync`: reference greedy loop without pipelining, same `wired_limit` context, identical output text |
| Design | 20 cells (engine × N), shuffled with a fixed seed in each of 15 repetitions: 300 measured requests |
| Warm-up | 3 requests per engine, excluded |
| Fit | Weighted least squares of decode on N − 1 (weights 1/N), bootstrap 95 % CI |

The protocol and hypotheses were committed before the run: [README.md](README.md).

## Evaluation

### Hypotheses

| ID | Hypothesis | Result | Verdict |
|---|---|---|---|
| H1 | Decode time is linear in N | R² = 0.99948 (pipelined), 0.99822 (sync) | **Supported** |
| H2 | TPOT is close to the bandwidth floor (15–20 ms) | 18.88 ms [18.81, 18.96] | **Supported** |
| H3 | The fixed cost is the wasted pipelined step | Tail 14.0 ms pipelined vs 0.3 ms sync, at every N | **Supported** |
| H4 | Runtime Stability's 33 ms = 1 decode step + fixed cost | 18.7 + 14.1 = 32.7 ms; N = 2 measured 32.6 ms; Runtime Stability 33.4 ms | **Supported** |

<p align="center"><sub><em>Table 1: Pre-registered hypotheses and outcomes.</em></sub></p>

| Engine | Fixed cost (95 % CI) | TPOT (95 % CI) | R² |
|---|---|---|---|
| mlx-lm (pipelined) | 14.0 ms [13.9, 14.1] | 18.88 ms [18.81, 18.96] | 0.99948 |
| Sync control | 0.3 ms [0.2, 0.3] | 19.99 ms [19.91, 20.09] | 0.99822 |

<p align="center"><sub><em>Table 2: Fit of decode = fixed + (N − 1) × TPOT. Full per-N table: <a href="figures/results.md">figures/results.md</a>.</em></sub></p>

### Decode Time Is Linear in N

<div align="center">
<img src="figures/01_decode_vs_n.svg" width="850">
</div>
<p align="center"><sub><em>Figure 1: Decode time (E2E − TTFT) versus N, log–log. Faint points: individual requests. Large points: median per N. Lines: weighted fit. The two engines converge for long outputs and differ sharply for short ones.</em></sub></p>

Both engines follow the linear model over three orders of magnitude. The difference between them is
entirely in the intercept: at N = 1 the pipelined engine spends 14.0 ms after its only token, the sync
control 0.3 ms.

### The Fixed Cost Is the Pipelined Step

<div align="center">
<img src="figures/02_tail_by_engine.svg" width="850">
</div>
<p align="center"><sub><em>Figure 2: Tail (time between the last returned token and the end of the call), median per N. The pipelined tail is constant at 14 ms; without pipelining it vanishes.</em></sub></p>

The tail does not depend on N (13.9–14.7 ms), which rules out per-token work. It disappears when the only
change is removing the one-step-ahead pipeline, while the generated text is identical. The tail is
shorter than one full step (14.0 vs 18.9 ms) because the wasted step starts running before the last
token is returned.

### Explaining Runtime Stability's 33 ms

<div align="center">
<img src="figures/04_explaining_33ms.svg" width="850">
</div>
<p align="center"><sub><em>Figure 3: Time after the first token. Runtime Stability (natural end-of-sequence) and this experiment at N = 2 (forced length) match the model of one decode step plus the fixed tail within 1 ms.</em></sub></p>

The answer to the experiment's question: **57 % of the 33 ms is computation (one decode step) and 43 % is
a fixed engine cost** (the wasted pipelined step and its synchronization). The match also shows that
stopping on end-of-sequence and stopping on `max_tokens` cost the same.

### Per-Token Cost

<div align="center">
<img src="figures/03_tpot_vs_n.svg" width="850">
</div>
<p align="center"><sub><em>Figure 4: TPOT (median inter-token latency within a request) versus N. Band: 10th–90th percentile over repetitions.</em></sub></p>

TPOT is 18.6 ms for short outputs and 18.9 ms at N = 512: attention over a longer context adds
~0.5 ms per token over 512 tokens. Pipelining hides 1.1 ms per token (19.99 − 18.88), which is the
host-side work of building the next step's graph while the GPU computes. At 18.9 ms per token, decoding
runs at ~53 tokens/s, consistent with reading ~2.3 GB of weights per token at ~120 GB/s effective
bandwidth.

### KV Cache Growth

<div align="center">
<img src="figures/05_itl_trace.svg" width="900">
</div>
<p align="center"><sub><em>Figure 5: Inter-token latency at each output position for N = 512 (median over 15 repetitions). Dashed lines: positions where the total context crosses 256 and 512 tokens.</em></sub></p>

Two spikes of ~4 ms appear at exactly the positions where the context (46 prompt tokens + generated
tokens) crosses 256 and 512. mlx-lm's `KVCache` grows in steps of 256 positions (`KVCache.step = 256`)
and reallocates with `mx.concatenate`, copying the whole cache. The pipelined engine shows the spike one
position earlier (it computes one step ahead) followed by a dip (the next step overlaps). The cost is
small at this context size but grows with the size of the cache being copied.

### When Does Pipelining Pay Off?

| N | E2E pipelined | E2E sync | Decode pipelined | Decode sync |
|---|---|---|---|---|
| 1 | 138.3 | 109.1 | 14.0 | 0.3 |
| 2 | 156.9 | 128.9 | 32.6 | 20.1 |
| 8 | 269.6 | 247.0 | 144.2 | 138.2 |
| 16 | 419.0 | 404.9 | 293.8 | 296.0 |
| 32 | 715.5 | 719.8 | 591.4 | 611.2 |
| 512 | 9794.2 | 10331.1 | 9670.8 | 10222.9 |

<p align="center"><sub><em>Table 3: Medians in ms. Sync is faster for short outputs; pipelined is faster for long ones.</em></sub></p>

Pipelining costs 13.7 ms once and saves 1.1 ms per token. On decode time alone it breaks even at
**N ≈ 13 tokens**; on end-to-end latency, including the TTFT difference below, at **N ≈ 28 tokens**. For
the classification workload (N = 2), the standard engine is **12.5 ms slower in decode and 28 ms slower
end to end (+22 %)** than a non-pipelined loop. For long replies (N = 512) it is 5 % faster.

## Open Question: TTFT Is 16 ms Higher With Pipelining

The pipelined engine's TTFT is 124.4 ms versus 108.7 ms for the sync control, at every N, and the
difference also appears in the prefill time reported by mlx-lm (123.8 vs 108.5 ms). Two candidate
explanations, **not tested here**:

1. **The first token waits for the second step.** At n = 0, `generate_step` launches step 2 *before*
   calling `mx.eval` on the first token. If both land in the same GPU command buffer, the first token is
   only available when step 2 also finishes (~16 ms, close to one decode step).
2. **Prompt processing differs.** mlx-lm runs the prompt in two model calls (all tokens but the last, then
   the last one), the sync control in one.

This matters more than the tail for short outputs and is the subject of the next experiment.

## Limitations

1. **Battery power.** The run was recorded on battery, against the protocol's recommendation. TTFT and
   decode values agree with Runtime Stability (on AC power) within 2 %, but absolute numbers should be
   confirmed on AC power.
2. **Single run, single session.** Fit confidence intervals are tight, but run-to-run variance is not
   measured here.
3. **Sync control is not a production engine.** It shows what pipelining costs and saves, not what an
   optimized alternative would achieve.
4. **End-of-sequence masking** makes the model generate past the natural end of its reply. Per-token
   compute depends on context length, not content, so timings are unaffected; text quality is not
   evaluated.
5. **Short context only** (up to 558 tokens). TPOT growth and KV cache reallocation cost at long context
   are not characterized.

## How to Reproduce

```bash
uv sync
make bench-length   # ~12 min; writes runs/<timestamp>/
make figures        # regenerates figures/ (SVG + PNG) and figures/results.md
```

## Next Steps

| Experiment | Question |
|---|---|
| TTFT under pipelining | Is the 16 ms TTFT gap caused by the first token waiting for step 2, or by two-call prompt processing? |
| Repeat on AC power | Confirm absolute numbers and run-to-run variance |
| Long-context decode | How do TPOT and KV cache reallocation scale with context (2K–32K tokens)? |
| [Concurrency Scaling](../../level-2-real-world-workloads/concurrency-scaling/README.md) | Latency and throughput under concurrency |
