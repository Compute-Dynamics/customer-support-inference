# WL-03. Support conversation summarization

Does a longer support conversation take more time to process, and does a short summary still preserve the same facts?

## Protocol

Use four synthetic tickets. Each has a short transcript and two longer variants with the same substantive turns. The long variants use the same neutral exchanges in their original order. The prefix variant puts them before the first evidence turn. The distributed variant spreads them before and between evidence turns. The final evidence turn always ends the conversation. This holds the added text fixed for the placement comparison. Review the exchanges for plausible support dialogue and confirm that they add no issue, resolution, or pending action.

For each ticket, the pilot rubric covers four unweighted facts. These are experimental labels. The final priorities and the desired summary length for a support reader are open product decisions. Use a fixed instruction to write at most three sentences and a 96-token generation cap. Use Qwen3-4B INT4, the standard MLX streaming backend, greedy generation, and thinking disabled. Allow natural stops. Run serially in one process with one warm-up per cell followed by five measured requests per cell. Seed 31 shuffles the cell order within each repetition. Stop after the scheduled requests.

Reuse the tokenizer helper from Input Length Scaling and the same host timing boundaries and MLX-reported prefill estimate. The backend records prefill, time to first streamed token (TTFT), end-to-end generation latency (E2E), and input and output tokens. The manifest preserves the rendered prompt and exact evidence turns. Evidence positions are in tokens, estimated by encoding the prompt prefixes up to the start and end of each exact evidence span. Token merges at those boundaries can affect the count slightly. Positions refer to the full prompt, including the chat template.

Compare long minus short within each ticket and repetition. Report the median and range of those five timing differences. A consistent positive prefill difference supports a length cost on the tested construction. Mixed signs leave the per-ticket result inconclusive. The two length contrasts include the effect of inserted content and shifted evidence. Compare the long variants directly to check sensitivity to placement. If both preserve facts equally, prefer the variant with evidence distributed over more of the context at comparable token counts. A difference in quality calls for retaining both placements in a follow-up so that placement remains observable.

Score the first measured summary from each cell. The other repetitions are for timing. Check whether their text varies and report any variation. The grading packet presents the selected summaries in a seeded random order, with opaque IDs and the same canonical evidence for all three versions of each ticket. Mark each expected fact as present only if the summary states it accurately with the relevant qualifiers. Separately list each unsupported claim with a quote and reason. If a claim concerns a neutral exchange omitted from the packet, flag it for review against the full transcript after scoring. Track agreement on omissions and unsupported claims if a second annotator is available.

The pilot covers one model and device, four authored cases, and one longer context scale. Latency repeats do not add independent quality samples. Peak memory, finish reason, and raw token timing are available in the request records. Model load is outside each request. The pilot estimates a workload effect on this machine and does not establish a general length or quality curve.

## Reproduce

From the repository root on Apple Silicon with Metal access:

```bash
uv run python -m customer_support_inference.benchmarks.summarization
```

The runner writes a timestamped directory under `runs/`. Score its `grading-packet.json` before opening the condition key. Then use the analysis command in the [pilot report](report.md).
