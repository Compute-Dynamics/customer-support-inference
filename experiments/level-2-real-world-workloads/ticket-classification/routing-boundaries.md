# Routing boundaries for customer support tickets

## Development evidence

The original Bitext pilot used 28 cases per category. The reference prompt sent **11 of 28 `CANCEL` tickets to `FEEDBACK`** and none in the other direction. The 11 cases all carry the source intent `check_cancellation_fee`. Some ask about withdrawal fees or early termination penalties without using the word “cancel”, as in source rows 3904 and 2975. Development feedback examples use complaint or review intents.

The reference prompt sent **15 of 28 `DELIVERY` tickets to `SHIPPING`** and **one of 28 `SHIPPING` tickets to `DELIVERY`**. Delivery options and delivery periods account for the 15 errors. For example, row 12828 asks about shipping options, and row 13870 asks when a package will arrive. Row 23454 asks to set a delivery address and belongs to `SHIPPING`. For this taxonomy, the requested action separates the labels more reliably than the word “shipping” or “delivery”. [Original pilot results](runs/20261207-210202/summary.json)

## Confirmation design

The follow-up manifest was frozen before inspecting individual development errors and before writing the variant. It selects 220 tickets, 20 per category and one per near-duplicate group, from groups unused by either prior Bitext sample. Both prompts run on the same tickets at concurrency one. The variant adds four definitions to the reference prompt. It preserves the list of categories and the one-label response contract.

The focused comparison counts the two confusions in both directions. Macro-F1 captures changes elsewhere in the taxonomy. The latency measure includes rendering, generation, and parsing. The focused confidence interval uses paired bootstrap resampling within the four true categories. The overall intervals use the existing paired bootstrap.

[Confirmation manifest](boundary-manifest.json) · [Run configuration](runs/20261207-211647/config.json)

## The definitions improve routing with a 78 ms p95 cost

| Metric | Reference | Boundary definitions |
| --- | ---: | ---: |
| Correct classifications | 152 / 220 | 178 / 220 |
| Accuracy | 69.1% | 80.9% |
| Macro-F1 | 67.3% | 81.4% |
| Valid outputs | 220 / 220 | 220 / 220 |
| Decision p50 | 269 ms | 319 ms |
| Decision p95 | 289 ms | 367 ms |

The paired difference is **+14.1 percentage points of macro-F1** [95% CI +9.3 to +19.4] and **+78 ms at p95** [95% CI +70 to +89 ms]. The two target pairs account for 27 directed confusions under the reference and 11 under the variant, across the same 80 tickets. The paired change in targeted error rate is −20.0 percentage points [95% CI −28.8 to −11.3].

| True label | Predicted label in the target confusion | Reference errors | Boundary errors | Reference recall | Boundary recall |
| --- | --- | ---: | ---: | ---: | ---: |
| CANCEL | FEEDBACK | 10 | 1 | 10% | 90% |
| FEEDBACK | CANCEL | 0 | 0 | 80% | 90% |
| DELIVERY | SHIPPING | 14 | 4 | 25% | 80% |
| SHIPPING | DELIVERY | 3 | 6 | 85% | 70% |

The follow-up reference score uses a new sample. Compare the variants within this table. The improvement in the two pairs is asymmetric. In particular, the variant correctly routes three fewer `SHIPPING` tickets out of 20 in this sample.

**Recommendation.** Prefer the boundary definitions for a trial if the support team can absorb a p95 near 367 ms and the measured reduction in `SHIPPING` recall. The variant yields 26 more correct routes on 220 tickets and improves overall macro-F1. The support team owns the relative cost of the routing mistakes, the latency budget, and any decision to merge categories. The experiment uses one public hybrid-synthetic dataset with 20 cases per label.

[Full recall and confusion matrices](runs/20261207-211647/summary.json) · [Paired directional analysis](runs/20261207-211647/directions.json)
