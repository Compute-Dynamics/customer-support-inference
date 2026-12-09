# Where to try a support drafting assistant

## Refunds already issued

The model needs the issue status, refunded amount and currency, original payment destination, posting window, and follow-up channel and condition. The draft must confirm the completed refund and retain the correct destination, wait window, and next step. A customer request for a faster posting date does not authorize a guarantee.

## Account access

The model needs the verified recovery state, actions support actually completed, link destination and single-use status, expiry window, and customer steps. The draft must distinguish the link expiry from steps after sign-in. It must preserve relevant verification and revocation details and avoid asking for credentials or promising an undocumented recovery method. The context can describe the recovery link without exposing its secret value.

## Measure agent time

Record a row per live review with an anonymized ticket ID, reviewer ID, hidden draft ID, request time, draft-ready time, acceptance time, number of edits, and any remaining policy issue. Capture acceptance when the agent approves the exact wording. Reconcile omissions and unsupported promises against the source record. Report medians and ranges by ticket family, plus the number and nature of errors. Treat a fast draft with unresolved required facts as a quality failure.

## Recommendation from this run

Try the existing concise instruction first for confirmed refunds, with human approval. Both refund replies from that instruction satisfied all four criteria. The checklist omitted the explicit duplicate-charge confirmation in one case and repeated information in the wallet case.

For an expired recovery link, try the checklist instruction with human approval. It eliminated two factual corrections at a median generation cost of 231 ms. If those two corrections would take an agent more than 231 ms in total and review takes the same time otherwise, the checklist would reduce total time. The pilot did not time agent corrections.

For a replaced authenticator, keep the checklist as the better draft candidate for internal review. It removed one omission but still missed the single-use constraint and added an unsupported instruction about credential use. Both variants require correction before sending.

The model generated 40 measured drafts on an Apple M3 Pro. Each set of five produced identical text and stopped naturally. One assistant assessed eight drafts against the shared sources while the variant labels were hidden. Text style can reveal the variant. There were no unsupported promises, but the replaced-authenticator replies both contained an unsupported instruction. The edits below count evidence-based corrections. They do not include wording preferences or measure time spent editing. No anonymized production tickets or human review sessions were available.

[Run configuration](runs/20261209-201551/config.json) · [Raw timings and drafts](runs/20261209-201551/requests.jsonl) · [Review notes and required edits](runs/20261209-201551/grades.json)

## Reproduce the results

From the repository root:

```bash
python3 experiments/level-2-real-world-workloads/response-generation/review-pilot/summarize.py experiments/level-2-real-world-workloads/response-generation/review-pilot/runs/20261209-201551
```

| Case | Checklist minus current generation time, median [range] ms | Omissions current → checklist | Unsupported promises current → checklist | Other unsupported current → checklist | Corrections current → checklist |
| --- | ---: | ---: | ---: | ---: | ---: |
| duplicate_charge | -216 [-397, -180] | 0 → 1 | 0 → 0 | 0 → 0 | 0 → 1 |
| login_lockout | -91 [-153, -38] | 2 → 1 | 0 → 0 | 1 → 1 | 3 → 2 |
| refund_wallet | +556 [+431, +841] | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| recovery_expired | +231 [+172, +354] | 2 → 0 | 0 → 0 | 0 → 0 | 2 → 0 |
