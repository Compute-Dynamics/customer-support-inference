# Customer support ticket routing on M3 Pro

**Qwen3‑4B‑4bit routed 75% of the reserved Bitext tickets correctly in about 292 ms at p95. Shortening the prompt saved 47 ms at p95, and the test did not establish that quality stayed within the preset margin.**

Compute Dynamics · December 7, 2026 · Qwen3‑4B‑4bit · MLX-LM 0.32.2

[Protocol and reproduction](README.md) · [Pilot results](runs/20261207-210202/summary.json) · [Paired Bitext results](runs/20261207-210331/summary.json) · [BANKING77 results](runs/20261207-210521/summary.json)

## Setup

Each request routes one ticket to one label at concurrency one on an Apple M3 Pro. The system runs on battery, local weights already loaded, thinking disabled, and greedy sampling. Time to decision includes prompt rendering, generation, and label parsing. The first-token timer starts inside the backend. Both prompts contain the same allowed labels.

The Bitext pilot uses 308 development tickets. The confirmation compares both prompts on the same 220 reserved tickets, with 20 per category and no detected near-duplicate group shared with development. The paired confidence intervals resample 198 groups. The majority baseline, chosen from the development partition, scores 9.1% on the balanced confirmation sample.

## A shorter prompt lowers latency and changes routing errors

| Bitext run | Tickets | Accuracy | Macro-F1 | Invalid | Median input tokens | TTFT p95 (ms) | Decision p50 (ms) | Decision p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development pilot | 308 | 76.9% | 76.0% | 0% | 110 | 222.3 | 269.3 | 291.1 |
| Reserved test, reference | 220 | 75.0% | 74.1% | 0% | 110 | 223.0 | 272.3 | 292.4 |
| Reserved test, compact | 220 | 70.9% | 70.6% | 0% | 68 | 174.7 | 221.9 | 245.0 |

![Per-category recall and decision latency for the paired Bitext test](figures/bitext-comparison.png)

*Figure 1. Both prompts see the same 220 test tickets. Recall is the share of tickets in each true category that the model routes correctly.*

The compact prompt's p95 change is **−47.4 ms [−48.3, −46.9]**, a reduction of 16.2%. Its macro-F1 change is **−3.5 percentage points [−8.7, +1.5]**. The lower bound falls below the preset −2-point margin. Keep the reference prompt under this rule.

With the reference prompt, 12 of 20 `DELIVERY` tickets route to `SHIPPING`. Eleven of 20 `CANCEL` tickets route to `FEEDBACK` and five to `REFUND`. The compact version improves `DELIVERY` recall from 8 to 15 out of 20, while `SHIPPING` recall drops from 18 to 10. A valid output format therefore gives little information about whether the destination is correct.

The 16 slowest pilot tickets have a median of four generated tokens, compared with three for the other 292 tickets. The median time after the first token is 74 ms versus 52 ms. Median input length is 109 versus 110 tokens. In this pilot, longer output is associated with the latency tail. On the reserved test, reducing input instructions also lowers the first-token time while the generated-token p50 and p95 stay at three and four.

| Reserved Bitext ticket length | Tickets | Reference p95 (ms) | Compact p95 (ms) |
| --- | ---: | ---: | ---: |
| Up to 7 normalized words | 87 | 292.2 | 237.9 |
| 8 to 14 words | 87 | 292.2 | 245.1 |
| 15 words or more | 46 | 293.3 | 245.2 |

## BANKING77 measures a finer routing task

On the separate balanced sample of 154 test queries, the reference prompt reaches **53.2% accuracy** and **51.0% macro-F1**. Four outputs are invalid. The median input has **454 tokens** with the 77 labels in the prompt. Time to decision is **801 ms at p50** and **880 ms at p95**. TTFT is **732 ms at p95**.

The BANKING77 task changes the domain, label count, and prompt length together. These measurements do not identify the individual effect of each change. Two queries per intent are enough to cover the taxonomy in this benchmark, with limited evidence for individual intents.

## Scope of the results

The audit verifies **902 measured requests** against pinned inputs and manifests. The samples balance classes and favor variation in ticket length. They describe routing on these two public datasets at concurrency one. They do not estimate the accuracy or latency distribution of a live support queue. Bitext uses hybrid synthetic data. The overlap of either dataset with model training is unknown. The split groups catch lexical variants, with incomplete coverage of semantic paraphrases.

On these inputs, the reference prompt meets the format requirement on Bitext, yet roughly one in four reserved tickets receives the wrong category. The highest-priority quality issue is separating overlapping routing labels such as `DELIVERY` and `SHIPPING`, and distinguishing `CANCEL` from `FEEDBACK`.
