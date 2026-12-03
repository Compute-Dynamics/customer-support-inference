# Pipelining Ablation: One Line of mlx-lm Costs 14 ms per Request

Level 1 · Characterization

By the Compute Dynamics team · 2026-12-03 · commit `f1eca41` · run `20261203-171956`

## Table of Contents
- [Pipelining Ablation: One Line of mlx-lm Costs 14 ms per Request](#pipelining-ablation-one-line-of-mlx-lm-costs-14-ms-per-request)
  - [Table of Contents](#table-of-contents)
  - [TL;DR](#tldr)
  - [Introduction](#introduction)
  - [Setup](#setup)
  - [Evaluation](#evaluation)
    - [Hypotheses](#hypotheses)
    - [The Tail Disappears With One Line](#the-tail-disappears-with-one-line)
    - [The Per-Token Gain Is Kept](#the-per-token-gain-is-kept)
    - [End-of-Sequence Stops Are Not Affected](#end-of-sequence-stops-are-not-affected)
    - [TTFT: The Open Question Is Only Partly Explained](#ttft-the-open-question-is-only-partly-explained)
  - [What This Means](#what-this-means)
  - [Limitations](#limitations)
  - [How to Reproduce](#how-to-reproduce)
  - [Next Steps](#next-steps)

## TL;DR

- **Changing one line of mlx-lm removes the 14 ms fixed cost** when generation stops on `max_tokens`:
  tail **14.2 → 0.3 ms** at every tested length, outputs identical.
- **The per-token benefit of pipelining is kept**: TPOT 18.88 ms patched vs 18.82 ms original
  (+0.06 ms), both ~1.1 ms faster than the non-pipelined control.
- **It does not help when generation stops on end-of-sequence** (tail 14.1 ms with or without the patch),
  as predicted: the engine cannot know in advance that a token is the last one.
- **Causal result**: the fixed cost measured in [Output Length Scaling](../output-length-scaling/report.md)
  is caused by that launched-but-unused step, not by anything else that differed in the control loop.
- **The 16 ms TTFT gap is only partly explained**: the patch saves 5.4 ms of TTFT at N = 1; ~11 ms remain
  unexplained.

## Introduction

Output Length Scaling found a constant 14 ms between the last generated token and the end of every mlx-lm
request, and attributed it to one-step-ahead pipelining by comparing with a hand-written loop. That loop
differs from mlx-lm in several ways, so the attribution was correlational. This experiment changes a
**single line** of mlx-lm and nothing else.

```diff
-            if n != max_tokens:
+            if max_tokens < 0 or n + 1 < max_tokens:
                 next_y, next_logprobs = _step(y)
                 mx.async_eval(next_y, next_logprobs)
```

The patched `generate_step` is rebuilt at runtime from the installed mlx-lm 0.32.2 source; a test checks
that exactly one line differs and the diff is stored in the run's `config.json`.

## Setup

| Item | Setting |
|---|---|
| Model | `mlx-community/Qwen3-4B-4bit` (INT4), revision `4dcb3d1` |
| Hardware | Apple M3 Pro, 18 GB, macOS 26.3, AC power, marimo closed, browser open (see Limitations) |
| Engines | `original` mlx-lm · `patched` mlx-lm with one line changed · `sync` non-pipelined control |
| Length stops | Reply-drafting prompt, end-of-sequence ignored, N = 1, 2, 8, 64 generated tokens |
| EOS stops | Classification prompt, natural end-of-sequence (1 token + EOS) |
| Design | 15 cells (stop × N × engine), shuffled with a fixed seed in each of 20 repetitions: 300 measured requests |

Protocol and pre-registered hypotheses: [README.md](README.md).

## Evaluation

### Hypotheses

| ID | Hypothesis | Result | Verdict |
|---|---|---|---|
| H1 | The patch removes the fixed cost on `max_tokens` stops | Tail 0.2–0.3 ms patched vs 14.1–14.2 ms original, N = 1–64 | **Supported** |
| H2 | The patch keeps the per-token gain | TPOT 18.88–18.90 ms patched, 18.82–18.83 original, 19.90–19.99 sync | **Supported** |
| H3 | The patch cannot help on EOS stops | Tail 14.1 ms patched and original | **Supported** |
| H4 | The patch does not change outputs | Identical text for all three engines in all 5 cells | **Supported** |
| H5 | The 16 ms TTFT gap comes from step 2 in flight | N = 1 TTFT: 119.4 patched vs 124.8 original vs 108.7 sync | **Refuted** (explains 5.4 of 16 ms) |

<p align="center"><sub><em>Table 1: Pre-registered hypotheses and outcomes. Full per-cell medians with 5th–95th percentiles: <a href="figures/results.md">figures/results.md</a>.</em></sub></p>

### The Tail Disappears With One Line

<div align="center">
<img src="figures/01_tail_by_engine.svg" width="900">
</div>
<p align="center"><sub><em>Figure 1: Tail (E2E − last token), median of 20 repetitions per cell. On max_tokens stops the patched engine matches the non-pipelined control; on end-of-sequence stops it matches the original.</em></sub></p>

On every length stop the patched tail is 0.2–0.3 ms (p95 ≤ 1.1 ms), the same as the control, against
14.1–14.2 ms for the original. Because nothing else changed, the 14 ms are the cost of computing, and then
waiting for, a step whose result is thrown away.

### The Per-Token Gain Is Kept

<div align="center">
<img src="figures/02_tpot_by_engine.svg" width="700">
</div>
<p align="center"><sub><em>Figure 2: TPOT (median inter-token latency, excluding the last gap). The patch only skips the final launch, so steady-state decoding is unchanged.</em></sub></p>

Patched TPOT is within 0.07 ms of the original and ~1.1 ms below the control. The patched engine is
therefore **the fastest of the three for every length stop**: at N = 2, decode takes 14.1 ms patched,
20.4 ms sync and 33.3 ms original.

### End-of-Sequence Stops Are Not Affected

When the model ends its answer with an end-of-sequence token, mlx-lm only learns that after computing
it, by which time the next step is already launched. The patch leaves this case unchanged (tail 14.1 ms
in both), which is the expected behaviour and the inherent price of pipelining. Avoiding it would require
not waiting for the unused step at the end (the `mx.synchronize()` in `wired_limit`), which this
experiment does not test.

### TTFT: The Open Question Is Only Partly Explained

<div align="center">
<img src="figures/03_ttft_by_engine.svg" width="900">
</div>
<p align="center"><sub><em>Figure 3: TTFT, median. The patch changes TTFT only at N = 1, where it also stops launching step 2 before the first token is returned.</em></sub></p>

At N = 1 the patch also removes the step launched *before* the first token is returned, and TTFT drops
by 5.4 ms (124.8 → 119.4). The sync control is still 10.7 ms faster, so most of the 16 ms TTFT gap comes
from something else; the remaining candidate is how mlx-lm processes the prompt (two model calls instead
of one). This is now the main open question for [Input Length Scaling](../README.md).

## What This Means

| Use case | Stop condition | Effect of the patch |
|---|---|---|
| Classification with `max_tokens = 1` (read the label token) | `max_tokens` | E2E 139.0 → 119.7 ms (−14 %), from the N = 1 cell (46-token prompt) |
| Fixed-length generation, any N | `max_tokens` | −14 ms per request, no per-token cost |
| Classification or reply ending naturally | end-of-sequence | No change |

<p align="center"><sub><em>Table 2: Medians from this run; E2E = TTFT + decode.</em></sub></p>

For mlx-lm, the `max_tokens` case is a clear, low-risk improvement: one line, no output change, no
throughput cost. The end-of-sequence case is a design trade-off rather than a defect. These results are
the evidence base for reporting the issue upstream (`ml-explore/mlx-lm`); an upstream patch must also
handle a corner case the experiment does not exercise (`generate_step` consumed directly with
`max_tokens = 1` and resumed after its single yield leaves `next_y` unbound).

## Limitations

1. **Browser open** during the run, against the protocol. Medians are consistent with the earlier runs;
   variance is slightly higher in the 95th percentiles.
2. **One machine, one model, one mlx-lm version** (0.32.2). The mechanism is in mlx-lm's code, so it is
   expected on other Apple Silicon machines, but the 14 ms value scales with the model's per-token cost.
3. **Single run**: the 14 ms effect is an order of magnitude larger than the 5th–95th percentile spread
   of the tail (≤ 1.7 ms), so the conclusions do not depend on run-to-run variance; exact values may
   shift slightly.

## How to Reproduce

```bash
uv sync
make bench-ablation   # ~3 min; writes runs/<timestamp>/ with the patch diff in config.json
make figures          # or: uv run python analysis/figures_pipelining_ablation.py
```

## Next Steps

| Step | Question |
|---|---|
| Report upstream | Open an issue on `ml-explore/mlx-lm` with this evidence, after checking it is not already known |
| Input Length Scaling | Does mlx-lm's two-call prompt processing explain the remaining ~11 ms of TTFT? |
| EOS stops | Can the final wait for the unused step be avoided safely? |
