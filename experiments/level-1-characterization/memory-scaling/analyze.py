"""Audit Memory Scaling runs and render the two memory curves."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

KV_BYTES_PER_POSITION = 144 * 1024
MIB = 1024**2
ROOT = Path(__file__).parent


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_text())


def analyze(folders):
    groups = defaultdict(list)
    growth = defaultdict(list)
    loaded = []
    versions = set()
    request_count = 0
    peak_deltas = []
    release_deltas = []
    prefill_dominates = 0

    for folder in folders:
        config = read(folder, "config")
        env = read(folder, "env")
        summary = read(folder, "summary")
        rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
        measured = [row for row in rows if row["phase"] == "measured"]
        if config["stage"] != "confirmation" or len(measured) != config["planned_measured_requests"]:
            raise ValueError(f"{folder} is not a complete confirmation session")
        by_key = {
            (row["length"], row["output_tokens"], row["rep"], row["scope"]): row for row in measured
        }
        if len(by_key) != len(measured) or summary["status"] != "complete" or summary["requests"] != len(measured):
            raise ValueError(f"{folder} has duplicate requests or an inconsistent summary")
        if len(summary["comparisons"]) * 2 != len(measured):
            raise ValueError(f"{folder} does not summarize all measured pairs")
        versions.add((
            env["model_revision"], env["mlx"], env["mlx_lm"], config["generate_step_sha256"]
        ))
        loaded.append(summary["model_loaded"])
        request_count += len(measured)

        for row in measured:
            if row["prompt_tokens"] != row["length"] or len(row["output_ids"]) != row["output_tokens"]:
                raise ValueError(f"{folder} has an unexpected request length")
            for sample in [row["final"], *row["phases"]]:
                if (sample["allocated_bytes"] != sample["capacity"] * KV_BYTES_PER_POSITION
                        or sample["positions"] > sample["capacity"]):
                    raise ValueError(f"Unexpected KV allocation at {sample['positions']} positions")
                if "peak_bytes" in sample and sample["peak_bytes"] < sample["active_bytes"]:
                    raise ValueError("Phase peak below the synchronized active allocation")

        for row in summary["comparisons"]:
            length, output_tokens = row["length"], row["output_tokens"]
            key = (length, output_tokens, row["rep"])
            whole = by_key.pop((*key, "whole"))
            diagnostic = by_key.pop((*key, "phases"))
            prefill, *decode = diagnostic["phases"]
            if whole["output_ids"] != diagnostic["output_ids"]:
                raise ValueError(f"Different output tokens in pair {key}")
            if (prefill["phase"] != "prefill" or prefill["positions"] != length
                    or any(sample["phase"] != "decode" for sample in decode)
                    or [sample["positions"] for sample in decode] != list(range(length + 1, length + output_tokens + 1))):
                raise ValueError(f"Unexpected phase boundaries in pair {key}")
            checks = {
                "whole_peak_bytes": whole["whole_peak_bytes"],
                "prefill_peak_bytes": prefill["peak_bytes"],
                "decode_peak_bytes": max(sample["peak_bytes"] for sample in decode),
                "prefill_kv_bytes": prefill["allocated_bytes"],
                "final_kv_bytes": whole["final"]["allocated_bytes"],
                "active_after_bytes": whole["after"]["active_bytes"],
                "reusable_after_bytes": whole["after"]["allocator_cache_bytes"],
                "growth": [{"from": previous, "to": current}
                           for previous, current in zip(diagnostic["phases"], decode)
                           if previous["capacity"] != current["capacity"]],
            }
            if any(row[field] != value for field, value in checks.items()):
                raise ValueError(f"Summary differs from raw records in pair {key}")
            prefill_dominates += row["prefill_peak_bytes"] > row["decode_peak_bytes"]
            peak_deltas.append(
                max(row["prefill_peak_bytes"], row["decode_peak_bytes"]) - row["whole_peak_bytes"]
            )
            release_deltas.append(row["active_after_bytes"] - config["model_loaded"]["active_bytes"])
            groups[length, output_tokens].append(row)
            if length == 46 and output_tokens == 467:
                for event in row["growth"]:
                    before, after = event["from"], event["to"]
                    growth[after["positions"]].append({
                        "capacity_before": before["capacity"],
                        "capacity_after": after["capacity"],
                        "allocated_before_mib": before["allocated_bytes"] / MIB,
                        "allocated_after_mib": after["allocated_bytes"] / MIB,
                        "peak_above_endpoints_mib": (
                            after["peak_bytes"] - max(before["active_bytes"], after["active_bytes"])
                        ) / MIB,
                    })

    if len(versions) != 1:
        raise ValueError("Confirmation sessions used different model or MLX revisions")
    cells = []
    for (length, output_tokens), rows in sorted(groups.items()):
        cell = {
            "input": length,
            "output": output_tokens,
            "pairs": len(rows),
            **{
                key.removesuffix("_bytes") + "_mib": median(row[key] for row in rows) / MIB
                for key in rows[0] if key.endswith("_bytes")
            },
        }
        peaks = [row["whole_peak_bytes"] / MIB for row in rows]
        cell["whole_peak_range_mib"] = [min(peaks), max(peaks)]
        differences = [
            (max(row["prefill_peak_bytes"], row["decode_peak_bytes"]) - row["whole_peak_bytes"]) / MIB
            for row in rows
        ]
        cell["diagnostic_peak_minus_whole_range_mib"] = [min(differences), max(differences)]
        cells.append(cell)
    return {
        "sessions": [folder.name for folder in folders],
        "measured_requests": request_count,
        "pairs_with_prefill_peak": prefill_dominates,
        "pairs_with_matching_peaks": peak_deltas.count(0),
        "diagnostic_peak_minus_whole_range_mib": [min(peak_deltas) / MIB, max(peak_deltas) / MIB],
        "active_after_minus_loaded_range_mib": [min(release_deltas) / MIB, max(release_deltas) / MIB],
        "loaded_mib": [{key: value / MIB for key, value in sample.items()} for sample in loaded],
        "cells": cells,
        "decode_growth": {
            position: {key: median(event[key] for event in events) for key in events[0]}
            for position, events in sorted(growth.items())
        },
    }


def render(results, out):
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    sweep = [cell for cell in results["cells"] if cell["output"] == 32]
    lengths = [cell["input"] for cell in sweep]
    for key, label in (("prefill_peak_mib", "Diagnostic prefill"), ("decode_peak_mib", "Diagnostic decode")):
        left.plot(lengths, [cell[key] / 1024 for cell in sweep], "o-", markersize=4, label=label)
    left.plot(lengths, [cell["whole_peak_mib"] / 1024 for cell in sweep], "o",
              markerfacecolor="none", markeredgecolor="black", markersize=8, label="Whole request")
    left.axhline(median(row["active_bytes"] for row in results["loaded_mib"]) / 1024,
                 color="gray", linestyle=":", label="Model loaded")
    left.set(xscale="log", xlabel="Input tokens (32 generated)", ylabel="Active MLX memory (GiB)",
             title="Peak memory by phase")
    left.set_xticks(lengths, [str(length) for length in lengths])
    left.legend(frameon=False)

    events = results["decode_growth"]
    for key, label in (("allocated_before_mib", "Before"), ("allocated_after_mib", "After")):
        offset = -0.18 if key == "allocated_before_mib" else 0.18
        right.bar([index + offset for index in range(len(events))],
                  [row[key] for row in events.values()], width=0.36, label=label)
    right.set(xticks=range(len(events)), xticklabels=list(events),
              xlabel="Context positions at growth", ylabel="Allocated KV cache (MiB)",
              title="KV cache growth during decode")
    right.legend(frameon=False)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "memory-scaling.png", dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    if len(args.sessions) < 2 or len({folder.resolve() for folder in args.sessions}) != len(args.sessions):
        parser.error("Use at least two distinct confirmation sessions")
    results = analyze(args.sessions)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(results, indent=2) + "\n")
    render(results, args.out)


if __name__ == "__main__":
    main()
