# Input Length Scaling

How do time to first token (TTFT), prefill throughput, memory use, and decoding change as the Qwen3-4B-4bit prompt grows?

## Protocol

Run one request at a time with the pipelined MLX-LM engine, greedy sampling, end-of-sequence masking, and a fresh KV cache. The main sweep generates exactly 32 tokens per request. Use the drafting ticket from *Output Length Scaling* as the shortest input. Extend the other inputs with repeatable text before the ticket. The runner verifies the token count after applying the chat template and records the input and output token IDs.

Warm up each cell twice. Execute each measured block in a seeded random order. The primary run uses eight blocks and a 1.8× to 2.2× band for approximately linear growth under doubling. A doubling exceeds the band when its bootstrap interval lies entirely above 2.2× in both sessions. Test chunk boundaries at adjacent lengths and by changing the block size. Fit the affine model on 46, 128, 512, 2,048, and 8,192 tokens, then predict 256, 1,024, and 4,096.

## Measurement windows

| Field | Measurement |
|---|---|
| `ttft_ms` | Time from call start to the first `stream_generate` response, including tokenization on the text path |
| `prefill_ms` | `1000 × L / prompt_tps`. The MLX-LM timer runs from generator start to the first token. It includes first-token computation and sampling plus submission of the next step. |
| `prefix_ms` | Time between callbacks 0 and L−1. MLX-LM evaluates each block's KV state before calling back. This window ends before the forward pass for the final prompt token. Throughput counts L−1 tokens. |
| `isolated_prefill_ms` | Time from callback 0 to forced evaluation of the final prompt token's logits, before sampling and next-step submission. This variant tests the cost of the additional synchronization. |
| `tpot_ms` | Median inter-token interval after the first two intervals and before the finalization interval |
| `peak_memory_gb` | Peak active MLX allocations during the request in decimal GB, including model weights |
| `kv_allocated_bytes` | Capacity of the KV buffers after instrumented decoding, including slots reserved by the allocator |

The pretokenized variant passes the same IDs to the engine and times encoding separately. Both 46-token ablation variants generate one token and use the *Pipelining Ablation* patch to skip the final lookahead launch. The control processes the entire prompt in the first model call with the same sampling and pipelining policy.

## Reproduction

```bash
export HF_HUB_OFFLINE=1
.venv/bin/python -m customer_support_inference.benchmarks.input_length_scaling pilot
.venv/bin/python -m customer_support_inference.benchmarks.input_length_scaling main
.venv/bin/python -m customer_support_inference.benchmarks.input_length_scaling mechanism --alternate-step 1024
.venv/bin/python -m customer_support_inference.benchmarks.input_length_scaling mechanism --reps 5 --seed 19
.venv/bin/python -m customer_support_inference.benchmarks.input_length_scaling replicate --reps 5 --seed 19
.venv/bin/python analysis/figures_input_length_scaling.py RUN_MAIN RUN_REPLICATE --pilot RUN_PILOT --mechanism RUN_MECHANISM_1024 --mechanism RUN_MECHANISM_1536 --out experiments/level-1-characterization/input-length-scaling/figures
```

Replace the `RUN_*` placeholders with the run directory paths. Each invocation writes configuration, environment, and request-level records to `runs/<timestamp>/`. The runner writes each request record as it completes.

## GPU trace analysis

Export the Metal System Trace intervals and align them with the runner's timestamps.

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun xctrace export --input prefill.trace --toc --output toc.xml
xcrun xctrace export --input prefill.trace \
  --xpath '/trace-toc/run/data/table[@schema="metal-gpu-intervals"]' \
  --output intervals.xml
.venv/bin/python experiments/level-1-characterization/input-length-scaling/profile/summarize.py \
  toc.xml intervals.xml PATH_TO_PROFILE_RUN/requests.jsonl PROFILE_OUTPUT
```

## References

- Sarathi-Serve separates the costs of linear layers and attention on Mistral-7B and A100. [Section 3.1, Figure 4](https://arxiv.org/html/2403.02310v3#S3.S1)
- DistServe describes KV reads across blocks and interference between prefill and decode requests. [Section 2.3](https://arxiv.org/html/2401.09670v3#S2.S3)
