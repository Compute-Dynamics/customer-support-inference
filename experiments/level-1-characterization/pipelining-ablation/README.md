# Pipelining Ablation — Protocol

> Level 1 · Characterization · Status: **done**, see [report.md](report.md) · Protocol written before the reference run

## Question

[Output Length Scaling](../output-length-scaling/report.md) attributed a constant **14 ms end-of-generation
cost** to mlx-lm's one-step-ahead pipelining, using a hand-written non-pipelined loop as control. That
control differs from mlx-lm in more than one way. This experiment asks the causal question directly:

> Does changing **one line** of mlx-lm, so that it stops launching a step after the last token allowed
> by `max_tokens`, remove the 14 ms, and does it keep the per-token benefit of pipelining?

## The patch

In `mlx_lm/generate.py`, `generate_step` (mlx-lm 0.32.2):

```diff
-            if n != max_tokens:
+            if max_tokens < 0 or n + 1 < max_tokens:
                 next_y, next_logprobs = _step(y)
                 mx.async_eval(next_y, next_logprobs)
```

The patched function is built at runtime from the installed source by replacing that single line
(`backends/mlx_patches.py`); a test checks that exactly one line differs, and the diff is stored in every
run's `config.json`. `max_tokens < 0` keeps mlx-lm's "no limit" mode.

**What the patch can and cannot do.** When generation stops because `max_tokens` is reached, the engine
knows in advance that the current token is the last one, so the extra step is avoidable. When it stops on
end-of-sequence, the engine only learns that after computing the token; the launched step is the inherent
price of pipelining, and the patch does not change it.

## Hypotheses

| ID | Hypothesis | Prediction | Refuted if |
|---|---|---|---|
| H1 | The one-line patch removes the fixed cost when stopping on `max_tokens` | Tail (E2E − last token): patched < 1 ms vs original ≈ 14 ms, at every N | Patched tail > 5 ms |
| H2 | The patch keeps the per-token benefit of pipelining | Patched TPOT within 0.2 ms of original TPOT, and lower than sync TPOT | Patched TPOT ≥ sync TPOT |
| H3 | The patch cannot help when stopping on end-of-sequence | EOS stop: patched tail ≈ original tail (≈ 14 ms) | Patched tail < 5 ms on EOS stop |
| H4 | The patch does not change outputs | Identical text for the three engines in every cell | Any text difference |
| H5 | The 16 ms TTFT gap (Output Length Scaling, open question) comes from step 2 being in flight before the first token is returned | At N = 1 the patch launches no step 2: patched TTFT ≈ sync TTFT (~109 ms) | Patched TTFT at N = 1 stays within 5 ms of original TTFT |

## Design

| Variable | Setting |
|---|---|
| Model | `mlx-community/Qwen3-4B-4bit` (INT4), revision `4dcb3d1` |
| Hardware | Apple M3 Pro, 18 GB, **AC power**, browser and marimo closed |
| Engines | `original` (mlx-lm as installed), `patched` (one line changed), `sync` (non-pipelined control loop) |
| Stop `length` | Reply-drafting prompt (Output Length Scaling), end-of-sequence ignored, N = 1, 2, 8, 64 |
| Stop `eos` | Classification prompt (Runtime Stability), natural end-of-sequence (1 token + EOS), max 128 |
| Order | All 15 (stop, N, engine) cells shuffled with a fixed seed within each repetition |
| Repetitions | 20 per cell (300 measured requests) |
| Warm-up | 2 per (stop, engine), excluded |
| Sampling | Greedy (deterministic) |

## Metrics

Same definitions as [Output Length Scaling](../output-length-scaling/README.md#metrics): TTFT, tail
(E2E − last token), decode (E2E − TTFT), TPOT (median inter-token latency excluding the last gap).

## Transparency note

During development, a 2-repetition smoke test (`/tmp`, not kept, browser open) was run to check the
code paths. It showed patched tails of ~0.3 ms on `length` stops, ~14 ms on `eos` stops, identical
texts, and a patched TTFT at N = 1 only ~4 ms below original. H1–H5 were written as originally
intended in the Output Length Scaling report; H5 is kept although the smoke test already suggests it
may be refuted.

## Reproduce

```bash
make bench-ablation
```

Results go to `runs/<timestamp>/` (`config.json` includes the exact patch diff).
