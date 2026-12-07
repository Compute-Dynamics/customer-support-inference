"""Recompute the startup and request results of a complete confirmation campaign."""

import argparse
import collections
import json
import statistics
from pathlib import Path

from customer_support_inference.benchmarks.cold_start import CONDITIONS, intervals, mean_ci, summarize


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_text())


def audit(root):
    config = read(root, "config")
    aggregate = read(root, "summary")
    blocks = []
    pids = set()
    environment = collections.defaultdict(set)
    conditions = collections.Counter()
    models = set()
    cache_states = set()
    for block in range(read(root, "pilot")["confirmation_blocks"]):
        cells = {}
        order = []
        for condition, (warmups, target) in CONDITIONS.items():
            run = root / f"confirm-{block:02d}-{condition}"
            observed = read(run, "summary")
            manifest = read(run, "config")
            env = read(run, "env")
            startup = read(run, "startup")
            rows = [json.loads(row) for row in (run / "requests.jsonl").read_text().splitlines()]
            assert observed["status"] == "complete", run
            assert manifest["profiler"] is None and manifest["concurrency"] == 1, run
            assert [r["prompt"] for r in rows] == warmups + [target] * 6, run
            assert [r["index"] for r in rows] == list(range(1, len(rows) + 1)), run
            assert [r["phase"] for r in rows] == ["warmup"] * len(warmups) + ["measured"] * 6, run
            assert all(r["prompt_tokens"] == manifest["prompts"][r["prompt"]]["tokens"] for r in rows), run
            assert {(r["text"], r["generation_tokens"]) for r in rows} == {("billing", 2)}, run
            assert env["clock"]["implementation"] == "mach_absolute_time()", run
            for key in ("chip", "macos", "mlx", "mlx_lm", "power_source", "low_power_mode"):
                environment[key].add(env[key])
            pids.add(env["pid"])
            models.add(env["model_revision"])
            cache_states.add(json.dumps(manifest["cache_before"], sort_keys=True))
            cache_states.add(json.dumps(observed["cache_after"], sort_keys=True))

            launch = observed["launch_ns"]
            reconstructed = intervals(launch, observed["child_exit_observed_ns"], startup)
            assert reconstructed["segments_ms"] == observed["segments_ms"], run
            assert 0 < env["model_load_s"] * 1000 <= reconstructed["segments_ms"]["load"], run
            first = rows[len(warmups)]["ttft_ms"]
            steady = statistics.median(r["ttft_ms"] for r in rows[-5:])
            markers = {(e.get("request"), e["name"]): e["ns"] for e in startup}
            warmup_ms = (markers[len(warmups) + 1, "generate_begin"] - markers[1, "generate_begin"]) / 1e6
            served_ms = (markers[len(warmups) + 1, "first_token"] - launch) / 1e6
            cells[condition] = {
                **reconstructed,
                "first_served_ttft_ms": first,
                "steady_ttft_ms": steady,
                "penalty_ms": first - steady,
                "warmup_ms": warmup_ms,
                "launch_to_first_served_ms": served_ms,
            }
            order.append((launch, condition))
        for position, (_, condition) in enumerate(sorted(order)):
            conditions[condition, position] += 1
        blocks.append(cells)

    assert len(set(conditions.values())) == 1
    assert len(pids) == sum(map(len, blocks))
    for key, value in summarize(blocks, config["seed"], config["margin_ms"]).items():
        assert value == aggregate[key], key
    cold = [block["zero"] for block in blocks]
    timing = [block["segments_ms"] for block in cold]
    before_first_request = [
        1 - block["segments_ms"]["generate_to_first_token"] / block["launch_to_first_token_ms"]
        for block in cold
    ]

    def spread(values):
        return {"median": statistics.median(values), "min": min(values), "max": max(values)}

    samples_file = root / "metal-cache-samples.jsonl"
    samples = [json.loads(row) for row in samples_file.read_text().splitlines()] if samples_file.exists() else []
    cache_file_sizes = collections.defaultdict(set)
    for sample in samples:
        for folder in sample["caches"].values():
            for path, metadata in folder.items():
                if isinstance(metadata, list):
                    cache_file_sizes[path].add(metadata[0])

    return {
        "processes": len(pids),
        "metal_cache_samples": len(samples),
        "metal_cache_sizes_changed": sorted(path for path, sizes in cache_file_sizes.items() if len(sizes) > 1),
        "snapshot_revisions": sorted(models),
        "observed_cache_metadata_states": len(cache_states),
        "environment": {key: sorted(values) for key, values in environment.items()},
        "startup_ms": {
            **{name: spread([segments[name] for segments in timing]) for name in timing[0]},
            "launch_to_first_token": spread([row["launch_to_first_token_ms"] for row in cold]),
        },
        "share_before_first_generation": spread(before_first_request),
        "penalty_ms_range": {
            key: spread([block[key]["penalty_ms"] for block in blocks]) for key in CONDITIONS
        },
        "launch_to_first_served_contrasts_ms": {
            f"{a}_minus_{b}": mean_ci([
                block[a]["launch_to_first_served_ms"] - block[b]["launch_to_first_served_ms"]
                for block in blocks
            ], config["seed"])
            for a, b in (("one", "zero"), ("three", "one"), ("new_length", "matched_length"),
                         ("new_length", "cold_long"))
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.campaign), indent=2))
