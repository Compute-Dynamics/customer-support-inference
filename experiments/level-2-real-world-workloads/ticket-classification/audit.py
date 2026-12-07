"""Recompute ticket routing metrics and verify case selection against the pinned inputs."""

import argparse
import hashlib
import json
from pathlib import Path

from customer_support_inference.benchmarks.classification_data import digest, prepare, read_rows
from customer_support_inference.benchmarks.ticket_classification import BOUNDARY_VARIANTS, VARIANTS, parse_label, summarize
from prepare_boundary import prepare as prepare_boundary

ROOT = Path(__file__).parent


def audit(folder, data):
    config = json.loads((folder / "config.json").read_text())
    boundary = config["stage"] == "boundary"
    manifest_path = ROOT / ("boundary-manifest.json" if boundary else f"{config['dataset']}-manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if config["manifest_sha256"] != hashlib.sha256(manifest_path.read_bytes()).hexdigest():
        raise ValueError(f"{folder} was recorded with another manifest")
    recreated_manifest = (
        prepare_boundary(data, ROOT / "bitext-manifest.json") if boundary
        else prepare(config["dataset"], data, manifest["seed"])
    )
    if manifest["sha256"] != digest(data) or manifest != recreated_manifest:
        raise ValueError(f"{folder} source or selection no longer matches")
    actual = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    measured = [row for row in actual if row["phase"] == "measured"]
    variants = {"boundary": BOUNDARY_VARIANTS, "confirmation": VARIANTS}.get(config["stage"], ("reference",))
    expected = {(index, variant) for index in manifest["split_indexes"][config["split"]] for variant in variants}
    if {(row["row"], row["variant"]) for row in measured} != expected or len(measured) != len(expected):
        raise ValueError(f"{folder} has missing or repeated measurements")
    source_rows = read_rows(config["dataset"], data)
    for row in measured:
        case = source_rows[row["row"]]
        if (row["gold"] != case["label"]
                or row["prediction"] != parse_label(row["text"], config["labels"], row["finish_reason"])
                or not 0 <= row["ttft_ms"] <= row["e2e_ms"] <= row["decision_ms"]):
            raise ValueError(f"{folder} has an inconsistent record for row {row['row']}")
    recreated = summarize(measured, config["labels"], manifest["majority_dev"], config["seed"])
    if recreated != json.loads((folder / "summary.json").read_text()):
        raise ValueError(f"{folder} summary does not match the raw records")
    return {"run": folder.name, "stage": config["stage"], "verified_requests": len(measured)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dataset_file", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.dataset_file)))


if __name__ == "__main__":
    main()
