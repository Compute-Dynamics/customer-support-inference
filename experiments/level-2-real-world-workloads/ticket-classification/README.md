# Customer support ticket routing

Evaluate short-output ticket routing with Qwen3‑4B‑4bit, MLX, one in-flight request, and thinking mode off. The answer is exactly one label from the dataset taxonomy. [Results](report.md)

## Data and evaluation

| Stage | Data | Selection |
| --- | --- | --- |
| Pilot | Bitext Customer Support, development partition | 28 examples per category, 308 total |
| Confirmation | Bitext Customer Support, reserved partition | 20 examples per category, 220 total, both prompts on each case |
| External | BANKING77, official test split | Two examples per intent, 154 total, reference prompt |

[Bitext dataset card](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) · [BANKING77 dataset card](https://huggingface.co/datasets/PolyAI/banking77)

Both manifests record the Hugging Face repository, immutable revision, file digest, seed, and selected zero-based row offsets. Bitext uses only the `instruction` as ticket text and `category` as the expected answer. BANKING77 uses `text` and the official label names. Bitext is hybrid synthetic and uses CDLA‑Sharing‑1.0. BANKING77 is a banking-domain evaluation under CC BY 4.0. The optional Tobi‑Bueck noncommercial dataset remains outside this run.

Bitext partitions connected groups after normalization and matching signatures that differ by at most one word deletion per ticket. This catches many template variations and punctuation differences. Semantic paraphrases beyond the signature rule can remain. Sampling balances labels and rotates among available word-count bands. BANKING77's 154-row sample characterizes this selected workload. It gives only two observations per intent.

Each batch warms up with a fixed text excluded from both datasets. The confirmation interleaves prompt variants on the same case and reverses the order on consecutive cases. The compact prompt reduces instruction text and keeps the labels and output contract. Both variants use greedy sampling and a 24-token limit. A wrong label, invalid output, or stop at the token budget is a classification error.

Measure host-side time through prompt rendering, generation, and parsing as time to decision. Record backend TTFT separately. Report accuracy, macro-F1, per-label recall, invalid output rate, and p50/p95 latency with ticket length bands. The comparison resamples paired near-duplicate clusters, with a fixed 0.02 absolute macro-F1 non-inferiority margin. Accept the compact prompt when the lower confidence bound is at least −0.02 and the upper bound for the p95 change is below zero. This assesses a prompt change within the benchmark distribution.

## Reproduce

From the repository root, download the pinned sources to a local directory.

```sh
R=experiments/level-2-real-world-workloads/ticket-classification
mkdir -p /tmp/wl01-data
curl -fL 'https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv' -o /tmp/wl01-data/bitext.csv
curl -fL 'https://huggingface.co/datasets/PolyAI/banking77/resolve/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/data/test-00000-of-00001.parquet' -o /tmp/wl01-data/banking77.parquet
uv pip install --target /tmp/wl01-data/vendor 'pyarrow==22.0.0'
```

With the local Qwen weights already cached, run the three stages on Apple Metal.

```sh
export HF_HUB_OFFLINE=1
uv run --offline python -m customer_support_inference.benchmarks.ticket_classification pilot /tmp/wl01-data/bitext.csv "$R/bitext-manifest.json"
uv run --offline python -m customer_support_inference.benchmarks.ticket_classification confirmation /tmp/wl01-data/bitext.csv "$R/bitext-manifest.json"
PYTHONPATH=/tmp/wl01-data/vendor uv run --offline python -m customer_support_inference.benchmarks.ticket_classification external /tmp/wl01-data/banking77.parquet "$R/banking77-manifest.json"
```

Run `audit.py RUN DATASET_FILE` with the same Python environment to regenerate the selection and check the recorded summary. The runner flushes records as they finish. A directory without a completion summary is a partial run.

Generate the paired comparison figure from a completed confirmation summary.

```sh
MPLBACKEND=Agg uv run --offline python "$R/plot.py" path/to/confirmation/summary.json "$R/figures/bitext-comparison.png"
```

## Routing boundary follow-up

Recreate the frozen selection, run the paired comparison, and audit the results with the pinned Bitext file.

```sh
uv run --offline python "$R/prepare_boundary.py" /tmp/wl01-data/bitext.csv
uv run --offline python -m customer_support_inference.benchmarks.ticket_classification boundary /tmp/wl01-data/bitext.csv "$R/boundary-manifest.json" --seed 8022
uv run --offline python "$R/audit.py" path/to/boundary-run /tmp/wl01-data/bitext.csv
uv run --offline python "$R/boundary_analysis.py" path/to/boundary-run
```

[Follow-up results](routing-boundaries.md)

Before publication, scan the staged blobs and explicit working-tree deliverables. The scanner prints the rule, path, and line numbers. It exits with status 1 when it finds a match.

```sh
python3 "$R/scan_publication.py" "$R" src/customer_support_inference/benchmarks/classification_data.py src/customer_support_inference/benchmarks/ticket_classification.py tests/test_ticket_classification.py README.md experiments/level-2-real-world-workloads/README.md
```
