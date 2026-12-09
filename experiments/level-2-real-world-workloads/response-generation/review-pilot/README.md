# Support drafting and review pilot

Compare the existing concise instruction with a concise instruction that names the mandatory fields. Use two synthetic cases for each ticket family, Qwen3-4B INT4, the standard MLX backend, greedy generation, and a shared 512-token cap. Keep the ticket, policy, and record unchanged inside each pair. The source fixtures contain no customer data.

Run one warm-up and five measured pairs per ticket. Alternate variant order and shuffle tickets within repetitions. Grade the first measured draft from each condition with the condition label hidden. Verify whether repeat drafts match. Count missed required items, unsupported promises, other unsupported statements, and distinct targeted corrections. One correction can fix several omissions. Count corrections as edits to independent clauses or as insertions of missing information. Record the correction in the grades.

Compare the median difference in paired generation times. For a live agent trial, record elapsed time from request submission to acceptance of the final wording, along with time to draft readiness and time spent reviewing and editing. Assign paired drafts to different reviewers or balance the order so a reviewer does not immediately see both answers to the same ticket. The difference in generation time gives the extra review time a faster draft can tolerate. This pilot does not measure live agent time.

Prefer an instruction that preserves every required item and introduces no unsupported claim. When both qualify, compare time and correction counts. When neither does, retain human review and report the remaining issues. The deployment trial should select its own tone, acceptance criteria, risk tolerance, and sending policy.

See the [deployment decision and measured results](decision.md). To repeat generation on Apple Silicon from the repository root, run:

```bash
uv run python experiments/level-2-real-world-workloads/response-generation/review-pilot/run.py
```
