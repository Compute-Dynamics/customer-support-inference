# Concurrency Scaling

Measure how simultaneous support tickets affect time to decision and useful throughput on one M3 Pro. [Results](report.md)

## Workload and timing

Use the pinned Bitext CSV and the boundary-definition prompt from [Customer Support Ticket Routing](../ticket-classification/routing-boundaries.md). The benchmark selects 16 tickets from the shortest quartile and 16 from the longest quartile of the existing 220-ticket confirmation set. The quartiles use normalized word counts. The model receives the original ticket text. The same 32 tickets run in each condition; the order changes between blocks. At concurrency one, the client checks the HTTP prompt token counts and compares predictions to the recorded in-process run for those exact tickets.

Each cell runs on a warm server. Each request uses a fresh TCP connection. The client prepares connections before the send barrier for bursts and the first sustained group. The timed window starts at release. Sustained replacement requests include connection setup. The installed MLX server sends SSE progress comments as well as output. The client counts the first nonempty generated text as its first-output marker, and records the routing decision at the finish event after validating the label. The request ends when the SSE stream reaches `[DONE]`. Trace timestamps use the client's monotonic clock. The send marker records when the complete request write returns to the client.

- **Burst.** A barrier releases groups of 1, 2, 4, or 8. The next group waits until the previous group finishes. Burst throughput divides completed or correct requests by the sum of the active wave durations.
- **Sustained.** One request replaces each completed one until the shared list is empty. The window includes the initial fill and final drain. Its throughput divides completed or correct requests by the elapsed wall time.
- **Failures.** Persist each result immediately. Stop after the first failed cell and preserve its result and the completed cells. A request can finish successfully over HTTP and still produce a wrong or invalid category.

The model and tokenizer are already cached. Both measurements use greedy decoding, thinking off, an output cap of 24 tokens, and a single local server. The server allows 8 prompts during prefill and 8 requests during decode, with a prefill step size of 2,048 and no prompt cache across requests. The client sends no request seed so the server can take its batchable path. The traces verify zero reused prompt tokens.

## Reproduce the main campaign

Download the pinned Bitext file as described in the [routing protocol](../ticket-classification/README.md). In one terminal, start the local server with the measured settings.

```sh
HF_HUB_OFFLINE=1 uv run --offline python -m mlx_lm.server \
  --host 127.0.0.1 --port 18764 --model mlx-community/Qwen3-4B-4bit \
  --decode-concurrency 8 --prompt-concurrency 8 --prefill-step-size 2048 \
  --prompt-cache-size 0 --chat-template-args '{"enable_thinking":false}'
```

In another terminal, run the load client, then audit the completed traces and regenerate the figure.

```sh
R=experiments/level-2-real-world-workloads/concurrency-scaling
run="$R/runs/my-new-run"
uv run --offline python -m customer_support_inference.benchmarks.concurrency_scaling /tmp/wl01-data/bitext.csv "$run"
MPLBACKEND=Agg uv run --offline python "$R/analyze.py" "$run" "$R/figures"
```

## Reproduce the AIPerf check

Pin AIPerf 0.14.0 in an isolated environment. Point `TOKENIZER` to the local snapshot directory for the same model. Keep the payload and full AIPerf export local; both contain source text. The extraction script emits joined timestamps, ticket IDs, and generated labels.

```sh
uv run --offline python -m customer_support_inference.benchmarks.concurrency_scaling \
  /tmp/wl01-data/bitext.csv unused --pilot-file /tmp/concurrency-payloads.jsonl --pilot-count 32
HF_HUB_OFFLINE=1 aiperf profile -m mlx-community/Qwen3-4B-4bit \
  --url http://127.0.0.1:18764 --endpoint-type chat --streaming \
  --input-file /tmp/concurrency-payloads.jsonl --custom-dataset-type raw_payload \
  --tokenizer "$TOKENIZER" --request-count 32 --concurrency 4 --warmup-request-count 4 \
  --dataset-sampling-strategy sequential --use-server-token-count \
  --export-level raw --export-http-trace --no-server-metrics --no-gpu-telemetry \
  --artifact-dir /tmp/concurrency-aiperf-c4
uv run --offline python "$R/read_aiperf.py" /tmp/concurrency-aiperf-c4 /tmp/wl01-data/bitext.csv 32
```

Repeat with concurrency 8 and a distinct artifact directory. For the four-request pilot, use `--pilot-count 4`, `--request-count 4`, and one warm-up request.

## Inspect batching

Run `observe_batches.py` in place of `python -m mlx_lm.server`, with the same server flags and `BATCH_EVENTS_PATH` set to an output JSONL path. In a separate diagnostic run, send one four-ticket burst and one eight-ticket burst with the same preconnected load client. The probe records batch admissions and the request IDs observed at each prefill or decode step. Use the resulting events to check that batching takes place. Keep this instrumented run outside the latency comparison.
