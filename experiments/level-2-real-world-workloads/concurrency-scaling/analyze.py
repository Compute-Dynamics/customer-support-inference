"""Audit concurrency traces and render p95 latency against useful throughput."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from customer_support_inference.benchmarks.concurrency_scaling import percentiles, summarize
from customer_support_inference.benchmarks.ticket_classification import parse_label

LEVELS = (1, 2, 4, 8)
MODES = ("burst", "sustained")


def read(path):
    return json.loads(path.read_text())


def inflight(rows):
    events = sorted((t, delta) for row in rows
                    for t, delta in ((row["sent_ns"], 1), (row["end_ns"], -1)))
    count = peak = 0
    for _, delta in events:
        count += delta
        peak = max(peak, count)
    return peak


def audit(folder):
    config = read(folder / "config.json")
    recorded = read(folder / "summary.json")
    if recorded["status"] != "complete":
        raise ValueError(f"{folder} is incomplete")
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    cases = {case["row"]: case for case in config["cases"]}
    parity = {row["row"]: row for row in rows if row["phase"] == "parity"}
    if set(parity) != set(cases) or len(parity) != recorded["parity_cases"]:
        raise ValueError("HTTP reference set is incomplete")
    if sum(row["prediction"] == cases[index]["local_label"] for index, row in parity.items()) != recorded["parity_label_matches"]:
        raise ValueError("HTTP parity differs from recorded summary")

    groups = defaultdict(list)
    for row in rows:
        if row["phase"] == "measured":
            groups[row["block"], row["mode"], row["concurrency"]].append(row)
    if len(groups) != len(recorded["cells"]) or len(groups) != config["blocks"] * 8:
        raise ValueError("Some measured cells are missing")
    by_condition = defaultdict(list)
    for summary in recorded["cells"]:
        key = (summary["block"], summary["mode"], summary["concurrency"])
        selected = groups[key]
        block, mode, concurrency = key
        if set(row["row"] for row in selected) != set(cases) or len(selected) != len(cases):
            raise ValueError(f"Different workload in {key}")
        if summarize(selected, mode) != {k: v for k, v in summary.items() if k not in {"block", "mode", "concurrency"}}:
            raise ValueError(f"Metrics disagree in {key}")
        for row in selected:
            times = [row[field] for field in ("start_ns", "write_start_ns", "sent_ns", "decision_ns", "end_ns")]
            if (row["error"] or times != sorted(times)
                    or row["prompt_tokens"] != cases[row["row"]]["local_prompt_tokens"]
                    or row["cached_tokens"] != 0
                    or row["prediction"] != parse_label(row["output"], config["labels"], row["finish_reason"])):
                raise ValueError(f"Invalid HTTP timeline, label, or changed input in {key}")
        peak = inflight(selected)
        if peak != concurrency:
            raise ValueError(f"Expected {concurrency} measured outstanding requests in {key}, saw {peak}")
        if mode == "burst":
            waves = defaultdict(list)
            for row in selected:
                waves[row["wave"]].append(row)
            previous_end = 0
            for number in sorted(waves):
                wave = waves[number]
                started = min(row["start_ns"] for row in wave)
                if len(wave) != concurrency or started < previous_end:
                    raise ValueError(f"Incorrect burst size or overlapping waves in {key}")
                previous_end = max(row["end_ns"] for row in wave)
        by_condition[mode, concurrency].append((summary, selected))

    results = []
    for mode in MODES:
        for concurrency in LEVELS:
            entries = by_condition[mode, concurrency]
            samples = [row for _, block in entries for row in block]
            stats = summarize(
                [{**row, "wave": (row["block"], row["wave"])} for row in samples], mode
            )
            p95s = [entry["decision_ms"]["p95"] for entry, _ in entries]
            rates = [entry["correct_per_s"] for entry, _ in entries]
            stats.update(
                mode=mode, concurrency=concurrency,
                span_decision_p95_ms=[min(p95s), max(p95s)],
                span_correct_per_s=[min(rates), max(rates)],
                block_p95_ms=p95s, block_correct_per_s=rates,
                verdict_changes_vs_http_reference=sum(row["prediction"] != parity[row["row"]]["prediction"] for row in samples),
            )
            stats["by_band"] = {}
            for band in ("short", "long"):
                selected = [row for row in samples if row["band"] == band]
                stats["by_band"][band] = {
                    "n": len(selected),
                    "correct": sum(row["prediction"] == row["gold"] for row in selected),
                    "decision_ms": percentiles([(row["decision_ns"] - row["start_ns"]) / 1e6 for row in selected]),
                }
            if mode == "burst":
                spreads = defaultdict(list)
                for row in samples:
                    spreads[row["wave_release_ns"]].append(row["sent_ns"])
                stats["max_wave_send_spread_ms"] = max((max(values) - min(values)) / 1e6 for values in spreads.values())
                releases = {row["wave_release_ns"] for row in samples}
                if len(releases) != len(samples) // concurrency:
                    raise ValueError("Burst release timestamps are not unique")
            results.append(stats)
    return {"parity_label_matches": recorded["parity_label_matches"], "cells": results}


def render(results, path):
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7, 4.5))
    for mode, marker, color in (("burst", "o", "#335f83"), ("sustained", "s", "#a75124")):
        cells = [x for x in results["cells"] if x["mode"] == mode]
        axis.plot([x["decision_ms"]["p95"] for x in cells], [x["correct_per_s"] for x in cells],
                  marker=marker, color=color, label=mode.capitalize())
        for x in cells:
            axis.annotate(str(x["concurrency"]), (x["decision_ms"]["p95"], x["correct_per_s"]),
                          xytext=(5, 6 if mode == "sustained" else -11), textcoords="offset points")
    axis.set(xlabel="Time to routing decision, p95 (ms)", ylabel="Correct classifications per second")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = audit(args.run)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    render(result, args.out / "latency-throughput.png")


if __name__ == "__main__":
    main()
