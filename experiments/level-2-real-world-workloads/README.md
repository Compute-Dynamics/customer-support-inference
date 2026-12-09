# Level 2 — Real-World Workloads

**Goal**: build workloads that are representative of customer support traffic, so that performance is
measured on what production actually sends rather than on a single synthetic prompt: varied ticket
lengths, mixed tasks, and several customers at the same time.

| Experiment | Scientific question | Status |
|---|---|---|
| [Customer Support Ticket Routing](ticket-classification/report.md) | How quickly and accurately can the model route varied support tickets? | Complete |
| [Concurrency Scaling](concurrency-scaling/README.md) | How do latency and throughput change when several requests arrive at the same time? | Complete |
| [Summarization](summarization/README.md) | How does conversation length affect prefill and summary fidelity? | Pilot |
| [Response Generation](response-generation/README.md) | Does a concise instruction shorten the wait for a complete customer reply? | Pilot |
