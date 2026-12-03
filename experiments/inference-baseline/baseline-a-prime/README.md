# Baseline A′ — Decode cost

> Status: **planned**

## Question

What is the true per-token decode cost (TPOT / ITL) of Qwen3-4B INT4 on an M3 Pro, and where do the
~33 ms observed for a single decode step in [Baseline A](../baseline-a/report.md) come from?

## Hypotheses

- H1: at steady state, TPOT is close to the memory-bandwidth floor (~15–20 ms per token).
- H2: the extra cost in Baseline A comes from end-of-generation handling (synchronization,
  finalization), not from decoding itself.

## Planned protocol

Same setup as Baseline A, except:

| Variable | Setting |
|---|---|
| Task | Draft a reply to the customer (long output) |
| Max tokens | 256, with a forced fixed output length to compare runs |
| Added metrics | Per-token ITL (already in `token_times_ms`), mean TPOT, decode throughput |
