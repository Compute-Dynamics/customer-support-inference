"""Print paired timing and blinded review results."""

import json
import sys
from pathlib import Path
from statistics import median


def main(run):
    key = json.loads((run / "grading-key.json").read_text())
    packet = json.loads((run / "grading-packet.json").read_text())
    grades = json.loads((run / "grades.json").read_text())
    config = json.loads((run / "config.json").read_text())
    rows = [json.loads(line) for line in (run / "requests.jsonl").read_text().splitlines()]
    measured = [row for row in rows if row["phase"] == "measured"]
    index = {(r["ticket"], r["variant"], r["rep"]): r for r in measured}
    reps = config["reps"]
    variants = ("current", "checklist")
    expected = {(ticket, variant, rep) for ticket in config["cases"] for variant in variants for rep in range(reps)}
    if not set(key) == set(packet) == set(grades) or set(index) != expected or len(measured) != len(expected):
        raise ValueError("Missing or duplicate requests or grades")
    scored = {}
    for blind_id, ref in key.items():
        cell = ref["ticket"], ref["variant"]
        row = index[(*cell, ref["rep"])]
        grade = grades[blind_id]
        if (cell in scored or row["text"] != packet[blind_id]["draft"]
                or not set(grade["omissions"]) <= set(range(1, len(packet[blind_id]["criteria"]) + 1))):
            raise ValueError(f"{blind_id}: inconsistent grade")
        scored[cell] = grade
    print("| Case | Checklist minus current generation time, median [range] ms | Omissions current → checklist | Unsupported promises current → checklist | Other unsupported current → checklist | Corrections current → checklist |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for ticket in config["cases"]:
        groups = [[index[ticket, variant, rep] for rep in range(reps)] for variant in variants]
        for group in groups:
            if len({r["text"] for r in group}) != 1 or any(r["finish_reason"] != "stop" for r in group):
                raise ValueError(f"{ticket}: grading assumes identical, naturally stopped drafts within each cell")
        deltas = [b["e2e_ms"] - a["e2e_ms"] for a, b in zip(*groups, strict=True)]
        counts = [
            " → ".join(str(len(scored[ticket, variant][field])) for variant in variants)
            for field in ("omissions", "promises", "unsupported", "corrections")
        ]
        print(f"| {ticket} | {median(deltas):+.0f} [{min(deltas):+.0f}, {max(deltas):+.0f}] | " + " | ".join(counts) + " |")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
