# Response Generation pilot

Can a concise instruction shorten the wait for a complete customer reply? Output Length Scaling measures how generation time grows with token count. This pilot tests whether asking for fewer words saves time while preserving the answer, policy limits, and next steps.

## Design

Use three synthetic tickets. For each ticket, give the model the same ticket, case record, and policy excerpts. Change only the style instruction. The detailed instruction asks for explanations. The concise instruction asks for the same required information in fewer words. The provisional scoring grid cites the source for each requirement and stays outside the model prompt.

Run Qwen3-4B INT4 through the standard MLX streaming backend in a single process at concurrency one. Use greedy generation with thinking disabled, normal end-of-sequence handling, and a shared 512-token cap. Run one warm-up per ticket and variant, then five measured pairs per ticket. Shuffle ticket order within each repetition and reverse the variant order between repetitions and across ticket positions. Stop after the scheduled requests. Record finish reasons and flag any cap stops. The initial 320-token run hit the cap. The report keeps that run as a calibration and uses a full second run at 512 tokens for the comparison.

The starting hypothesis is that concise instructions shorten total generation time mainly by reducing generated tokens. Record input and output tokens, estimated prefill, time to first streamed token (TTFT), time after the first token, finalization time after the last token, and end-to-end generation latency. Use the same steady-state time per output token (TPOT) statistic as Output Length Scaling. It is the median interval between streamed tokens with the last interval omitted. Compare prompt token counts, prefill, and TTFT to look for an input-side difference. A small input difference remains a descriptive observation because the instructions differ in wording too.

Compare paired timing differences within each ticket. Report the median and range across five pairs. For each pair, split the post-first-token difference into the change in generation count at the detailed reply's mean interval, the change in mean interval at the concise reply's interval count, and the change in finalization time. This arithmetic explains the measured gap. It does not isolate a causal effect of output length from the choice of generated text.

Grade every distinct measured reply per ticket once. Hide its variant and present the replies in a seeded random order. Mark each sourced criterion as satisfied or missing. Report coverage, policy compliance, and actionability separately. Record unsupported promises, other unsupported statements, and incomplete replies. If wording reveals a variant, the scoring packet still withholds explicit labels. Assess agreement if a second annotator is available.

Recommend the concise instruction for a ticket only if it finishes faster in all five pairs, all expected elements are present, there are no new errors or unsupported promises, and all concise replies stop naturally. Report the ticket-specific result and preserve any cases where the speed gain comes with an omission. The user decides which requirements, level of detail, and tone should govern a production reply. Three synthetic tickets and one machine support a pilot conclusion, with no production latency target.

## Run

From the repository root on Apple Silicon with Metal access:

```bash
uv run python -m customer_support_inference.benchmarks.response_generation
```

The runner writes the rendered prompts, sources, timing traces, and grading packet under `runs/`. Grade the packet before opening the condition key. See the [pilot report](report.md) for reproduction of the paired table.
