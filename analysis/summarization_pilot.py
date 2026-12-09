"""Regenerate the WL-03 tables from the manifest, request rows, and blind grades."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text())


def format_range(values):
    return f"{median(values):.1f} [{min(values):.1f}, {max(values):.1f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    config = load(run / "config.json")
    rows = [json.loads(line) for line in (run / "requests.jsonl").read_text().splitlines()]
    key = load(run / "grading-key.json")
    packet = {item["id"]: item for item in load(run / "grading-packet.json")}
    grades = load(run / "grades.json")
    if set(grades) != set(key) or set(packet) != set(key):
        raise ValueError("The grading packet, key, and grades must cover the same IDs")
    measured = {(r["case"], r["variant"], r["rep"]): r for r in rows if r["phase"] == "measured"}
    expected_count = len(config["inputs"]) * config["reps"]
    if len(measured) != expected_count or sum(r["phase"] == "measured" for r in rows) != expected_count:
        raise ValueError("Missing or duplicate measured requests")
    by_cell = {}
    for item in config["inputs"]:
        cell = item["case"], item["variant"]
        group = [measured[*cell, rep] for rep in range(config["reps"])]
        for row in group:
            if row["prompt_tokens"] != item["prompt_tokens"] or not 1 <= row["generation_tokens"] <= config["max_tokens"]:
                raise ValueError(f"{cell}: unexpected token counts")
            if not row["text"] or row["finish_reason"] not in {"stop", "length"}:
                raise ValueError(f"{cell}: empty or failed generation")
            if not 0 < row["ttft_ms"] <= row["e2e_ms"] or row["prefill_ms"] <= 0:
                raise ValueError(f"{cell}: unexpected timing")
        by_cell[cell] = group

    quality = {}
    for blind_id, condition in key.items():
        cell = condition["case"], condition["variant"]
        row = measured[*cell, condition["rep"]]
        grade = grades[blind_id]
        ids = {fact["id"] for fact in packet[blind_id]["rubric"]}
        present = grade["present"]
        if packet[blind_id]["summary"] != row["text"] or not set(present) <= ids or len(set(present)) != len(present):
            raise ValueError(f"{blind_id}: invalid summary or fact IDs")
        if cell in quality:
            raise ValueError(f"{cell}: duplicate quality assessment")
        quality[cell] = len(present), len(ids), len(grade["unsupported"])

    print("### Cell results\n")
    print("| Ticket | Variant | Input tokens | Evidence starts (%) | Prefill p50 (ms) | TTFT p50 (ms) | E2E p50 (ms) | Output tokens p50 | Distinct texts | Cap stops | Facts | Unsupported |")
    print("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    timing = ("prefill_ms", "ttft_ms", "e2e_ms")
    for item in config["inputs"]:
        cell = item["case"], item["variant"]
        group = by_cell[cell]
        length = item["prompt_tokens"]
        starts = ", ".join(f"{fact['start_token'] / length:.0%}" for fact in item["evidence"])
        medians = [f"{median(row[metric] for row in group):.1f}" for metric in timing]
        tokens = median(row["generation_tokens"] for row in group)
        distinct = len({row["text"] for row in group})
        caps = sum(row["finish_reason"] == "length" for row in group)
        present, total, unsupported = quality[cell]
        values = [*cell, length, starts, *medians, tokens, distinct, caps, f"{present}/{total}", unsupported]
        print("| " + " | ".join(map(str, values)) + " |")

    print("\n### Paired differences\n")
    print("| Ticket | Contrast | Δ input tokens | Δ prefill (ms) | Δ TTFT (ms) | Δ E2E (ms) | Δ output tokens | Δ facts | Δ unsupported |")
    print("| --- | --- | ---: | --- | --- | --- | --- | ---: | ---: |")
    for case in dict.fromkeys(item["case"] for item in config["inputs"]):
        for left, right in (("prefix", "short"), ("distributed", "short"), ("distributed", "prefix")):
            pairs = list(zip(by_cell[case, left], by_cell[case, right], strict=True))
            deltas = {
                metric: [a[metric] - b[metric] for a, b in pairs]
                for metric in ("prompt_tokens", *timing, "generation_tokens")
            }
            left_grade, right_grade = quality[case, left], quality[case, right]
            values = [
                case, f"{left} − {right}", deltas["prompt_tokens"][0],
                *(format_range(deltas[metric]) for metric in (*timing, "generation_tokens")),
                left_grade[0] - right_grade[0], left_grade[2] - right_grade[2],
            ]
            print("| " + " | ".join(map(str, values)) + " |")


if __name__ == "__main__":
    main()
