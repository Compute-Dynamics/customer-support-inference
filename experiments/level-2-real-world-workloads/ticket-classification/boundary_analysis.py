"""Count directed routing errors and report the paired target-error difference."""

import argparse
import json
from pathlib import Path

import numpy as np

PAIRS = (("CANCEL", "FEEDBACK"), ("DELIVERY", "SHIPPING"))


def analyze(folder):
    summary = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    variants = summary["variants"]
    targets = {a: b for first, second in PAIRS for a, b in ((first, second), (second, first))}
    results = {
        label: {
            "confused_with": other,
            **{
                name: {
                    "n": variant["per_label"][label]["support"],
                    "recall": variant["per_label"][label]["recall"],
                    "confused": variant["confusion"][label].get(other, 0),
                }
                for name, variant in variants.items()
            },
        }
        for label, other in targets.items()
    }

    paired = {}
    for row in rows:
        if row["phase"] == "measured" and row["gold"] in targets:
            paired.setdefault(row["gold"], {}).setdefault(row["row"], {})[row["variant"]] = (
                row["prediction"] == targets[row["gold"]]
            )
    deltas = [
        np.array([int(case["boundary"]) - int(case["reference"]) for case in group.values()])
        for group in paired.values()
    ]
    n = sum(map(len, deltas))
    rng = np.random.default_rng(8022)
    draws = sum(rng.choice(delta, (5000, len(delta)), replace=True).sum(axis=1) for delta in deltas) / n
    return {
        "directions": results,
        "boundary_minus_reference_target_error_rate": sum(delta.sum() for delta in deltas).item() / n,
        "target_error_rate_ci95": np.percentile(draws, (2.5, 97.5)).tolist(),
        "target_cases": n,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run), indent=2))
