"""Freeze a paired-test selection from Bitext groups unused in the initial ticket routing evaluation."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from customer_support_inference.benchmarks.classification_data import (
    digest,
    group_rows,
    read_rows,
    sample_by_label,
)

ROOT = Path(__file__).parent
SEED = 8021


def prepare(source, prior_path):
    prior = json.loads(prior_path.read_text())
    if digest(source) != prior["sha256"]:
        raise ValueError("Expected the pinned Bitext file")
    rows = read_rows("bitext", source)
    groups = group_rows(rows)
    previously_selected = set(prior["split_indexes"]["dev"] + prior["split_indexes"]["test"])
    eligible = [group for group in groups if previously_selected.isdisjoint(group)]
    rng = random.Random(SEED)
    representatives = [rng.choice(group) for group in eligible]
    indexes = sample_by_label(rows, representatives, 20, SEED)
    if {rows[index]["label"] for index in indexes} != set(prior["labels"]):
        raise ValueError("A category is absent from the confirmation selection")
    return {
        **{key: prior[key] for key in ("dataset", "source", "sha256", "labels", "source_rows", "group_count")},
        "seed": SEED,
        "split_indexes": {"test": indexes},
        "majority_dev": prior["majority_dev"],
        "previous_manifest_sha256": hashlib.sha256(prior_path.read_bytes()).hexdigest(),
        "eligible_groups": len(eligible),
        "excluded_groups": len(groups) - len(eligible),
        "cases_per_label": 20,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "boundary-manifest.json")
    args = parser.parse_args()
    args.out.write_text(json.dumps(prepare(args.data, ROOT / "bitext-manifest.json"), indent=2) + "\n")


if __name__ == "__main__":
    main()
