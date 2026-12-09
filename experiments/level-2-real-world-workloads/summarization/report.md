# WL-03 pilot results

[Protocol](README.md) · [Raw requests](runs/20261209-194028/requests.jsonl) · [Rendered prompts and evidence spans](runs/20261209-194028/config.json) · [Environment](runs/20261209-194028/env.json)

## Results

Adding 617 input tokens increased prompt processing time (prefill) in all 40 paired comparisons. The median increase for each ticket and placement was **857 to 937 ms**. The first token arrived **846 to 942 ms** later, and generation finished **888 to 1,252 ms** later. These ranges span the eight comparisons. The [paired differences](#paired-differences) show each median and its range across five repetitions.

The summaries kept fewer ticket facts when the conversation included extra exchanges. Some used sentences to describe chat etiquette and omitted the support outcome.

| Variant | Facts retained | Unsupported claims | Graded summaries |
| --- | ---: | ---: | ---: |
| Short | 15/16 | 1 | 4 |
| Long with prefix | 7/16 | 2 | 4 |
| Long with distributed exchanges | 5/16 | 3 | 4 |

## Why placement matters

Both long variants contain the same 16 exchanges and have the same token count for each ticket. In the prefix variant, the extra exchanges come before the four evidence turns. In the distributed variant, they appear before and between those turns. The final evidence turn always ends the conversation.

The distributed variant kept one more fact for the login ticket, one fewer for the damage ticket, and two fewer for the subscription ticket. The billing scores tied. Keep both placements in a follow-up so the benchmark can track how the position of evidence and its neighboring turns affect the summary. Use more varied filler exchanges before generalizing to real support conversations. The facts to prioritize and the target summary length remain product decisions.

The short-to-long comparison measures the combined effect of adding tokens, adding distracting content, and moving evidence. The equal-length comparison measures the effect of rearranging the same turns. The extra exchanges were plausible individually. Taken together, they overrepresent discussion about chat etiquette.

## Measurement and grading

The pilot ran four synthetic tickets on an Apple M3 Pro with 18 GB of unified memory, on battery with Low Power Mode off. It used Qwen3-4B INT4, MLX 0.32.5, and mlx-lm 0.32.2. Each ticket and variant had one warm-up and five measured requests. All 60 measured requests produced text, and each set of five produced identical summaries. Every response finished below the 96-token cap. Output length still varied between variants and contributed to differences in end-to-end time.

System swap usage rose from about 3.9 GB to 6.5 GB during the session. The run did not attribute paging to a process. Treat the timings as exploratory, especially the small prefill differences between equal-length variants. The manifest records source hashes because the pilot files were untracked when the benchmark captured the Git revision.

One assessor scored the first measured summary from each variant using the shuffled [grading packet](runs/20261209-194028/grading-packet.json) before opening the [condition key](runs/20261209-194028/grading-key.json). A fact counted only when the summary included all its qualifiers. The assessor counted unsupported claims separately. The full transcripts confirmed that some summaries mentioned the extra exchanges. Optional suggestions that the summaries turned into obligations still counted as unsupported.

## Reproduce the tables

Regenerate the tables from the request rows and [saved grades](runs/20261209-194028/grades.json).

```bash
python3 analysis/summarization_pilot.py experiments/level-2-real-world-workloads/summarization/runs/20261209-194028
```

In the tables, TTFT is time to first token, E2E is end-to-end generation time, and p50 is the median. The paired table shows the median and range of five timing differences for each ticket. The final two columns use one graded output per variant.

### Cell results

| Ticket | Variant | Input tokens | Evidence starts (%) | Prefill p50 (ms) | TTFT p50 (ms) | E2E p50 (ms) | Output tokens p50 | Distinct texts | Cap stops | Facts | Unsupported |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| duplicate_charge | short | 134 | 35%, 49%, 64%, 78% | 264.6 | 265.3 | 1561.5 | 68 | 1 | 0 | 4/4 | 0 |
| duplicate_charge | prefix | 751 | 88%, 91%, 94%, 96% | 1151.8 | 1153.0 | 2717.4 | 79 | 1 | 0 | 1/4 | 0 |
| duplicate_charge | distributed | 751 | 29%, 51%, 74%, 96% | 1152.6 | 1153.9 | 2674.1 | 75 | 1 | 0 | 1/4 | 1 |
| damaged_delivery | short | 116 | 41%, 54%, 66%, 77% | 221.5 | 222.3 | 1392.1 | 60 | 1 | 0 | 4/4 | 0 |
| damaged_delivery | prefix | 733 | 91%, 93%, 95%, 96% | 1105.8 | 1107.3 | 2279.9 | 58 | 1 | 0 | 4/4 | 0 |
| damaged_delivery | distributed | 733 | 30%, 52%, 75%, 96% | 1085.7 | 1091.2 | 2369.7 | 65 | 1 | 0 | 3/4 | 1 |
| login_lockout | short | 126 | 37%, 52%, 61%, 77% | 219.3 | 220.1 | 1676.3 | 77 | 1 | 0 | 4/4 | 0 |
| login_lockout | prefix | 743 | 89%, 92%, 93%, 96% | 1149.7 | 1151.2 | 2956.0 | 92 | 1 | 0 | 0/4 | 1 |
| login_lockout | distributed | 743 | 29%, 52%, 74%, 96% | 1155.9 | 1162.3 | 2600.8 | 70 | 1 | 0 | 1/4 | 1 |
| subscription_cancel | short | 132 | 36%, 50%, 62%, 80% | 270.2 | 276.6 | 1417.9 | 56 | 1 | 0 | 3/4 | 1 |
| subscription_cancel | prefix | 749 | 89%, 91%, 93%, 96% | 1151.5 | 1153.7 | 2444.7 | 64 | 1 | 0 | 2/4 | 1 |
| subscription_cancel | distributed | 749 | 29%, 51%, 74%, 96% | 1151.6 | 1153.7 | 2454.2 | 64 | 1 | 0 | 0/4 | 0 |

### Paired differences

| Ticket | Contrast | Δ input tokens | Δ prefill (ms) | Δ TTFT (ms) | Δ E2E (ms) | Δ output tokens | Δ facts | Δ unsupported |
| --- | --- | ---: | --- | --- | --- | --- | ---: | ---: |
| duplicate_charge | prefix − short | 617 | 885.6 [859.5, 888.1] | 886.2 [860.0, 888.7] | 1162.0 [1109.2, 1363.4] | 11.0 [11.0, 11.0] | -3 | 0 |
| duplicate_charge | distributed − short | 617 | 886.3 [864.2, 894.9] | 889.1 [865.2, 899.4] | 1089.2 [1068.9, 1122.0] | 7.0 [7.0, 7.0] | -3 | 1 |
| duplicate_charge | distributed − prefix | 0 | 0.9 [0.3, 25.8] | 1.3 [0.4, 30.4] | -72.8 [-294.5, 3.3] | -4.0 [-4.0, -4.0] | 0 | 1 |
| damaged_delivery | prefix − short | 617 | 884.7 [877.3, 889.4] | 884.2 [882.1, 893.4] | 887.8 [841.5, 978.3] | -2.0 [-2.0, -2.0] | 0 | 0 |
| damaged_delivery | distributed − short | 617 | 864.1 [855.9, 888.1] | 868.2 [853.8, 888.7] | 972.1 [810.1, 1067.5] | 5.0 [5.0, 5.0] | -1 | 1 |
| damaged_delivery | distributed − prefix | 0 | -18.5 [-29.0, 1.5] | -15.7 [-32.4, 1.3] | 47.5 [-31.4, 179.7] | 7.0 [7.0, 7.0] | -1 | 1 |
| login_lockout | prefix − short | 617 | 929.0 [898.4, 933.4] | 929.6 [899.2, 936.8] | 1251.7 [1143.9, 1298.8] | 15.0 [15.0, 15.0] | -4 | 1 |
| login_lockout | distributed − short | 617 | 936.6 [909.0, 1006.9] | 942.3 [910.2, 1008.0] | 903.1 [867.7, 1146.5] | -7.0 [-7.0, -7.0] | -3 | 1 |
| login_lockout | distributed − prefix | 0 | 24.8 [-24.3, 75.0] | 21.2 [-26.6, 75.4] | -321.7 [-384.0, -68.2] | -22.0 [-22.0, -22.0] | 1 | 0 |
| subscription_cancel | prefix − short | 617 | 885.8 [842.9, 913.6] | 846.4 [844.2, 915.2] | 1089.0 [963.8, 1278.1] | 8.0 [8.0, 8.0] | -1 | 0 |
| subscription_cancel | distributed − short | 617 | 856.6 [843.0, 891.2] | 852.0 [804.1, 894.7] | 1082.3 [959.3, 1142.0] | 8.0 [8.0, 8.0] | -3 | -1 |
| subscription_cancel | distributed − prefix | 0 | 0.1 [-44.6, 5.9] | -0.3 [-41.6, 8.2] | -4.7 [-136.2, 9.6] | 0.0 [0.0, 0.0] | -2 | -1 |
