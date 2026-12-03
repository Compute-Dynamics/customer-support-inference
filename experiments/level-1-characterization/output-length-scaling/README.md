# Output Length Scaling — Protocol

> Status: **in progress** · first report published in [report.md](report.md); AC-power rerun pending · Protocol written before the reference run

## Question

[Runtime Stability](../runtime-stability/report.md) measured **~33 ms between the first generated token and the end of
the request**, for an output of a single token plus end-of-sequence. Does that time come mainly from
**per-token computation** or from **fixed costs of the inference engine**?

## Mechanism under test

`mlx-lm`'s `generate_step` pipelines decoding: before returning token *n*, it already builds and
launches the computation of token *n + 1* (`mx.async_eval`). When generation stops, that last launched
step is never used, and `stream_generate` waits for it in `mx.synchronize()` when leaving its
`wired_limit` context. The engine therefore pays roughly **one wasted decode step at the end of every
request**, whatever the output length.

## Hypotheses

Decode time is modeled as `decode(N) = fixed + (N − 1) × TPOT`, with `decode = E2E − TTFT` and N the
number of generated tokens.

| ID | Hypothesis | Prediction | Refuted if |
|---|---|---|---|
| H1 | Decode time is linear in N | Weighted fit R² > 0.99 for both engines | Clear curvature, e.g. TPOT rising with context length |
| H2 | Per-token compute is close to the memory-bandwidth floor | Pipelined TPOT ≈ 15–20 ms | TPOT > 25 ms |
| H3 | The fixed cost is the wasted pipelined step | Pipelined: tail (E2E − last token) ≈ 10–20 ms at every N. Sync control: tail ≈ 0 | Sync tail is as large as pipelined tail |
| H4 | Runtime Stability's 33 ms = 1 decode step + fixed cost | Pipelined decode at N = 2 ≈ TPOT + tail ≈ 33 ms | N = 2 differs from 33 ms by more than 5 ms |

## Design

| Variable | Setting |
|---|---|
| Model | `mlx-community/Qwen3-4B-4bit` (INT4) |
| Hardware | Apple M3 Pro, 18 GB, AC power |
| Prompt | Draft a reply to the same customer ticket as Runtime Stability (46 prompt tokens), thinking disabled |
| **Factor 1: output length N** | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 tokens |
| **Factor 2: engine** | `pipelined` = `mlx-lm` `stream_generate`; `sync` = reference greedy loop that evaluates each step before building the next (control, same `wired_limit` context) |
| Exact length | End-of-sequence tokens masked by a logits processor, so every request generates exactly N tokens |
| Sampling | Greedy (deterministic). Both engines produce the same text |
| Order | All 20 (engine, N) cells shuffled with a fixed seed within each repetition, to decorrelate drift from the factors |
| Repetitions | 15 per cell (300 measured requests) |
| Warm-up | 3 requests per engine at N = 16, excluded |
| Concurrency | 1 |

## Metrics

| Metric | Definition |
|---|---|
| **TTFT** | Call start → first generated token |
| **ITL** | Gaps between consecutive generated tokens |
| **TPOT** | Median ITL within a request, excluding the last gap |
| **Tail** | E2E − time of the last generated token (end-of-generation cost) |
| **Decode** | E2E − TTFT |
| **Fit** | Weighted least squares of decode on (N − 1), weights 1/N; bootstrap 95 % CI (2,000 resamples) |

## Threats to validity

- **Masking end-of-sequence** forces generation past the natural end of the reply. That changes the
  text but not the per-token compute, which depends only on context length.
- **The sync control is not production code.** It only shows what the engine costs without
  pipelining, not what an optimized alternative engine would cost.
- **Prompt prefill differs slightly** between engines: `mlx-lm` processes the prompt in two calls. Only
  decode-side metrics are compared.
- **Single session, single machine**, same limits as Runtime Stability.

## Reproduce

```bash
make bench-length
```

Results go to `runs/<timestamp>/` (`config.json`, `env.json`, `requests.jsonl`, `summary.json`).
