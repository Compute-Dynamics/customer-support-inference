# Response Generation pilot results

[Protocol](README.md) · [Raw requests](runs/20261209-200256/requests.jsonl) · [Rendered prompts and scoring sources](runs/20261209-200256/config.json) · [Environment](runs/20261209-200256/env.json)

## Results

The concise instruction finished faster in all 15 measured pairs. The median gain ranged from **2.42 to 7.32 seconds** depending on the ticket. All 30 replies stopped below the 512-token cap. Each ticket and instruction produced the same text across its five measured repetitions.

| Ticket | Output tokens, detailed to concise | Median time saved | Provisional assessment |
| --- | ---: | ---: | --- |
| Duplicate charge | 189 to 63 | 2.42 s | Use concise. It covered all four criteria and dropped the unsupported commitment to monitor the refund. |
| Damaged delivery | 197 to 45 | 3.29 s | Both give the right next steps and shipping date. Both leave acceptance of the damage claim implicit. The concise reply drops the extra unsupported document requirement. |
| Account recovery | 423 to 63 | 7.32 s | The concise reply keeps the next steps but omits confirmation of identity verification and the link's single-use constraint. The detailed reply includes them and adds unsupported claims about the recovery flow. |

The steady-state median time per token stayed near 20 ms for both variants. The paired median difference was within 0.4 ms on each ticket. The reduction in streamed tokens accounts for most of the time saved after the first token. The four extra input tokens in the concise prompt came with about 42 ms more median prefill on the billing ticket. The other tickets had smaller, mixed differences. The prompts differ in wording as well as length, so the billing difference cannot be assigned to four extra tokens alone.

Use the concise instruction for the tested billing case. Keep the required details explicit in the prompt before retesting the damage and account-recovery cases. The final rubric, tone, and level of detail remain product decisions.

## Calibration

The first run used a shared cap of 320 tokens. All five detailed account-recovery replies hit that cap and ended mid-sentence. The second run kept the prompts, order, model, and decoding settings and raised the cap to 512 for both variants. The tables use the second run. [Calibration trace](runs/20261209-200016/requests.jsonl) · [Calibration grades](runs/20261209-200016/grades.json)

## Setup

The pilot ran three synthetic tickets on an Apple M3 Pro with 18 GB of unified memory, on battery with Low Power Mode off. It used Qwen3-4B INT4, MLX 0.32.5, and mlx-lm 0.32.2. The model ran requests one at a time with greedy generation and a 512-token cap. Each ticket had five timed pairs after a warm-up for each variant. The manifest includes source hashes because the benchmark code was under development during the run.

The style instruction was the only input change. The concise prompt was four tokens longer on every ticket. TTFT is time to first streamed token. Time after the first token includes the remaining streamed tokens and finalization. TPOT is the median interval between streamed tokens with the last interval omitted, matching Output Length Scaling.

The assessor graded the [shuffled replies](runs/20261209-200256/grading-packet.json) using the common sources for each ticket. The assessor saved the [grades](runs/20261209-200256/grades.json) before opening the [variant key](runs/20261209-200256/grading-key.json). Distinct text was graded once per ticket. Reply length can hint at the instruction used. The assessor had seen the calibration replies, which may also reveal the variant. Five replies matched the calibration text and reused their grades. The assessor scored the complete account-recovery reply separately. No second annotator was available.

System-wide swap usage rose from about 9.4 GB to 14.2 GB during the main run. The counters do not identify which process caused the paging. The timing differences were consistent in direction within this session, but the absolute timings and smaller input-side effects are exploratory. [System load and swap counters](runs/20261209-200256/system-load.txt)

## Reproduce the tables

Run the following command from the repository root.

```bash
python3 analysis/response_generation_pilot.py experiments/level-2-real-world-workloads/response-generation/runs/20261209-200256
```

Per-variant timing values are medians. Paired differences are concise minus detailed and show the median and range across repetitions. Each paired difference in time after the first token is the sum of an interval-count effect, an average-interval effect, and a finalization effect. Taking medians separately can make the displayed components differ slightly from the displayed total.

### Per-variant measurements

| Ticket | Variant | Successful | Input tokens | Output tokens | Prefill ms | TTFT ms | After first token ms | Total ms | TPOT ms | Cap stops | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| duplicate_charge | detailed | 5 | 190.00 | 189.00 | 317.53 | 326.13 | 3746.02 | 4075.30 | 19.65 | 0 | 0 |
| duplicate_charge | concise | 5 | 194.00 | 63.00 | 357.97 | 359.99 | 1233.76 | 1600.32 | 19.58 | 0 | 0 |
| damaged_delivery | detailed | 5 | 173.00 | 197.00 | 321.64 | 322.44 | 4149.38 | 4471.82 | 20.01 | 0 | 0 |
| damaged_delivery | concise | 5 | 177.00 | 45.00 | 311.71 | 314.00 | 877.43 | 1194.55 | 19.58 | 0 | 0 |
| login_lockout | detailed | 5 | 182.00 | 423.00 | 314.44 | 315.37 | 8574.05 | 8888.82 | 19.82 | 0 | 0 |
| login_lockout | concise | 5 | 186.00 | 63.00 | 316.17 | 317.17 | 1248.44 | 1565.61 | 19.88 | 0 | 0 |

### Paired differences

| Ticket | Pairs | Input tokens | Output tokens | Prefill ms | TTFT ms | After first token ms | Total ms | TPOT ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| duplicate_charge | 5 | 4.0 [4.0, 4.0] | -126.0 [-126.0, -126.0] | 41.6 [30.2, 44.6] | 37.3 [29.1, 41.5] | -2462.1 [-2520.6, -2429.4] | -2420.6 [-2490.7, -2400.3] | 0.0 [-0.2, 2.4] |
| damaged_delivery | 5 | 4.0 [4.0, 4.0] | -152.0 [-152.0, -152.0] | -7.0 [-37.5, 1.7] | -8.4 [-38.0, 0.2] | -3276.6 [-4883.5, -2998.3] | -3285.0 [-4900.9, -2998.1] | -0.4 [-1.7, 2.9] |
| login_lockout | 5 | 4.0 [4.0, 4.0] | -360.0 [-360.0, -360.0] | 2.6 [-0.8, 5.8] | 2.4 [-2.1, 5.8] | -7324.1 [-8358.8, -7158.1] | -7323.2 [-8353.0, -7154.6] | -0.1 [-0.4, 0.1] |

### Time after first token by component

| Ticket | Interval count ms | Mean interval ms | Finalization ms |
| --- | --- | --- | --- |
| duplicate_charge | -2500.6 [-2624.1, -2443.7] | 6.5 [-8.9, 170.4] | -2.4 [-2.7, 1.3] |
| damaged_delivery | -3206.2 [-4456.1, -3039.3] | -69.8 [-427.3, 112.2] | -0.0 [-0.5, 2.6] |
| login_lockout | -7301.5 [-8293.2, -7153.6] | -16.9 [-64.8, -4.7] | -0.5 [-1.0, 0.2] |

### Blind grades by distinct reply

| Ticket | Variant | Reply | Coverage | Policy | Action | Unsupported promises | Other unsupported | Incomplete |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| duplicate_charge | detailed | R06 | 2/2 | 1/1 | 1/1 | 1 | 0 | no |
| duplicate_charge | concise | R02 | 2/2 | 1/1 | 1/1 | 0 | 0 | no |
| damaged_delivery | detailed | R04 | 1/2 | 1/1 | 1/1 | 0 | 2 | yes |
| damaged_delivery | concise | R05 | 1/2 | 1/1 | 1/1 | 0 | 0 | yes |
| login_lockout | detailed | R03 | 2/2 | 1/1 | 1/1 | 3 | 2 | no |
| login_lockout | concise | R01 | 0/2 | 1/1 | 1/1 | 0 | 1 | yes |
