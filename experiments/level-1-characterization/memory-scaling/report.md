# Memory Scaling on M3 Pro

**Longer prompts increased peak memory during prefill. Longer answers grew the KV cache in steps, and the decode peaks stayed below the prefill peak in this workload.**

Compute Dynamics · December 7, 2026 · Qwen3-4B-4bit · MLX-LM 0.32.2

## Benchmark setup

Run one request at a time on Apple M3 Pro with 18 GiB of unified memory, MLX 0.32.5, and MLX-LM 0.32.2. The benchmark uses the same prompt builder and model revision as Input Length Scaling. It fixes the output at 32 tokens for the prompt sweep and fixes the prompt at 46 tokens for the output sweep. Output lengths are enforced by suppressing EOS.

A pilot checks short and long inputs and the first KV growth boundary. The first two confirmation sessions run two blocks each and the third runs one. Every block pairs the normal pipelined execution with an instrumented execution and checks that every generated token matches. The diagnostic prefill boundary is the evaluation of the final prompt logits. Decode starts with sampling and the first lookahead. All sessions use the new benchmark source in the working tree and run on battery with Low Power Mode off.

[Protocol and reproduction](README.md) · [Pilot](runs/20261207-202907/summary.json) · [Confirmation 1](runs/20261207-202923/summary.json) · [Confirmation 2](runs/20261207-203426/summary.json) · [Confirmation 3](runs/20261207-203932/summary.json)

![Peak active memory and cache capacity growth](figures/memory-scaling.png)

*Figure 1. Left: median peaks with 32 output tokens. The open circles show the peak of the normal request. They coincide with the diagnostic prefill curve. Right: cache capacity before and after each growth event during decode.*

[Audited measurements](figures/analysis.json)

## The peak occurs during prefill

The loaded model uses **2.11 GiB** of active MLX memory before generation. The whole-request peak rises from **2.36 GiB at 46 input tokens** to **3.84 GiB at 8,192**. In all **75 pairs**, the diagnostic prefill peak exceeds the diagnostic decode peak and matches the whole-request peak byte for byte. The peak range within each configuration is at most 256 bytes.

| Input tokens | Whole peak (GiB) | Diagnostic decode peak (GiB) | KV at prefill end (MiB) | KV at request end (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 46 | 2.36 | 2.15 | 36 | 36 |
| 128 | 2.50 | 2.15 | 36 | 36 |
| 256 | 2.65 | 2.23 | 36 | 72 |
| 512 | 2.79 | 2.28 | 72 | 108 |
| 1,024 | 2.91 | 2.41 | 144 | 180 |
| 2,048 | 3.07 | 2.63 | 288 | 324 |
| 4,096 | 3.41 | 3.00 | 576 | 612 |
| 8,192 | 3.84 | 3.63 | 1152 | 1188 |

The table reports five paired repetitions per length. At 8,192 input tokens, the cache holds 1,152 MiB at the end of prefill. The first decode position requires another 36 MiB of reserved cache capacity. With the prompt fixed at 46 tokens, the whole-request peak stays at 2.36 GiB across the output sweep from 1 to 467 tokens.

## The cache grows at positions 257 and 513

Each occupied position needs **144 KiB** for the keys and values across 36 attention layers. The implementation allocates in blocks of 256 positions. A full new block adds **36 MiB** of capacity.

| Position after growth | Capacity before and after (positions) | Allocated KV before and after (MiB) | Decode step peak above both adjacent active readings (MiB) |
| ---: | ---: | ---: | ---: |
| 257 | 256 to 512 | 36 to 72 | 47.0 |
| 513 | 512 to 768 | 72 to 108 | 70.0 |

The last column measures the extra active peak in the step where growth occurs. It can include other allocations during that step.

## Active memory returns to the loaded level

After each standard request drains the stream and releases its KV cache, active MLX memory returns to **2.11 GiB**. The allocator still holds buffers for reuse. After the 8,192-token request, the median retained allocator cache is **1.47 GiB**. These measurements cover the MLX allocator. They do not measure total process or system memory pressure.

The limits of this result are one model, one in-flight request, a maximum prompt of 8,192 tokens, and a maximum forced output of 467 tokens. The synchronized diagnostic can alter memory lifetimes. The measured equality of diagnostic and standard peaks applies to this workload.
