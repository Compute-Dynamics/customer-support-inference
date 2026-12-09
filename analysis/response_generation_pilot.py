"""Regenerate the Response Generation pilot tables from raw requests and grades."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text())


def interval(values):
    return f"{median(values):.1f} [{min(values):.1f}, {max(values):.1f}]"


def table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")


def measure_pair(concise, detailed):
    metrics = ("prompt_tokens", "generation_tokens", "prefill_ms", "ttft_ms", "decode_ms", "e2e_ms", "tpot_ms")
    changes = {metric: concise[metric] - detailed[metric] for metric in metrics}
    long_intervals, short_intervals = detailed["itl_ms"], concise["itl_ms"]
    mean_long = sum(long_intervals) / len(long_intervals)
    mean_short = sum(short_intervals) / len(short_intervals)
    changes["count_ms"] = (len(short_intervals) - len(long_intervals)) * mean_long
    changes["interval_ms"] = len(short_intervals) * (mean_short - mean_long)
    changes["tail_ms"] = concise["tail_ms"] - detailed["tail_ms"]
    if not isclose(
        changes["decode_ms"], sum(changes[k] for k in ("count_ms", "interval_ms", "tail_ms")),
        abs_tol=1e-6,
    ):
        raise ValueError("Decode timing does not reconcile with the streamed trace")
    return changes


def read_grades(run, rows, cases):
    grades = load(run / "grades.json")
    key = load(run / "grading-key.json")
    packet = {item["id"]: item for item in load(run / "grading-packet.json")}
    if not set(grades) == set(key) == set(packet):
        raise ValueError("Grading packet, key, and grades must cover the same IDs")
    scores = defaultdict(dict)
    assigned = set()
    for blind_id, refs in key.items():
        response = packet[blind_id]
        grade = grades[blind_id]
        required = len(response["criteria"])
        if any(not isinstance(i, int) or not 1 <= i <= required for i in grade["satisfied"]):
            raise ValueError(f"{blind_id}: unknown criterion")
        if len(set(grade["satisfied"])) != len(grade["satisfied"]):
            raise ValueError(f"{blind_id}: duplicate criterion")
        for ref in refs:
            ticket, variant, rep = ref["ticket"], ref["variant"], ref["rep"]
            request_id = ticket, variant, rep
            if (request_id in assigned or rows[request_id]["text"] != response["reply"]
                    or cases[ticket]["sources"] != response["sources"]
                    or cases[ticket]["criteria"] != response["criteria"]):
                raise ValueError(f"{blind_id}: inconsistent grade mapping")
            _, _, cap_stop = scores[ticket, variant].get(blind_id, (None, None, False))
            scores[ticket, variant][blind_id] = (
                response["criteria"], grade, cap_stop or rows[request_id]["finish_reason"] == "length",
            )
            assigned.add(request_id)
    if assigned != {request_id for request_id, row in rows.items() if "error" not in row}:
        raise ValueError("Every successful measured output must be assigned a grade")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    config = load(run / "config.json")
    raw = [json.loads(line) for line in (run / "requests.jsonl").read_text().splitlines()]
    requested = [row for row in raw if row["phase"] == "measured"]
    rows = {(r["ticket"], r["variant"], r["rep"]): r for r in requested}
    reps = config["reps"]
    tickets = config["cases"]
    variants = config["styles"]
    expected = {(ticket, variant, rep) for ticket in tickets for variant in variants for rep in range(reps)}
    if set(rows) != expected or len(requested) != len(expected):
        raise ValueError("Missing or duplicate measured requests")
    scores = read_grades(run, rows, tickets)

    cells = []
    adjudication = []
    timing = []
    mechanisms = []
    for ticket in tickets:
        paired = []
        for rep in range(reps):
            concise, detailed = (rows[ticket, variant, rep] for variant in ("concise", "detailed"))
            if all("error" not in row and row["tpot_ms"] is not None for row in (concise, detailed)):
                paired.append(measure_pair(concise, detailed))
        fields = ("prompt_tokens", "generation_tokens", "prefill_ms", "ttft_ms", "decode_ms", "e2e_ms", "tpot_ms")
        timing.append([ticket, len(paired), *(interval([p[k] for p in paired]) if paired else "n/a" for k in fields)])
        fields = ("count_ms", "interval_ms", "tail_ms")
        mechanisms.append([ticket, *(interval([p[k] for p in paired]) if paired else "n/a" for k in fields)])
        for variant in variants:
            group = [rows[ticket, variant, rep] for rep in range(reps)]
            successful = [row for row in group if "error" not in row]
            for row in successful:
                expected_tokens = config["inputs"][ticket][variant]["prompt_tokens"]
                if (row["prompt_tokens"] != expected_tokens or row["generation_tokens"] != len(row["token_times_ms"])
                        or not 1 <= row["generation_tokens"] <= config["max_tokens"]
                        or row["finish_reason"] not in {"stop", "length"}):
                    raise ValueError(f"{ticket}/{variant}: unexpected token counts or finish reason")
            fields = ("prompt_tokens", "generation_tokens", "prefill_ms", "ttft_ms", "decode_ms", "e2e_ms", "tpot_ms")
            token_cap = sum(row["finish_reason"] == "length" for row in successful)
            distinct = scores[ticket, variant]
            medians = []
            for field in fields:
                values = [row[field] for row in successful if row[field] is not None]
                medians.append(f"{median(values):.2f}" if values else "n/a")
            cells.append([ticket, variant, len(successful), *medians, token_cap, reps - len(successful)])
            for blind_id, (criteria, grade, cap_stop) in distinct.items():
                categories = [
                    f"{sum(i in grade['satisfied'] and criterion[0] == category for i, criterion in enumerate(criteria, 1))}"
                    f"/{sum(criterion[0] == category for criterion in criteria)}"
                    for category in ("coverage", "policy", "action")
                ]
                adjudication.append([
                    ticket, variant, blind_id, *categories, len(grade["unsupported_promises"]),
                    len(grade["other_unsupported"]),
                    "yes" if cap_stop or len(grade["satisfied"]) < len(criteria) else "no",
                ])

    print("### Per-variant measurements\n")
    table(["Ticket", "Variant", "Successful", "Input tokens", "Output tokens", "Prefill ms", "TTFT ms",
           "After first token ms", "Total ms", "TPOT ms", "Cap stops", "Errors"], cells)
    print("\n### Paired differences\n")
    table(["Ticket", "Pairs", "Input tokens", "Output tokens", "Prefill ms", "TTFT ms",
           "After first token ms", "Total ms", "TPOT ms"], timing)
    print("\n### Time after first token by component\n")
    table(["Ticket", "Interval count ms", "Mean interval ms", "Finalization ms"], mechanisms)
    print("\n### Blind grades by distinct reply\n")
    table(["Ticket", "Variant", "Reply", "Coverage", "Policy", "Action", "Unsupported promises",
           "Other unsupported", "Incomplete"], adjudication)


if __name__ == "__main__":
    main()
