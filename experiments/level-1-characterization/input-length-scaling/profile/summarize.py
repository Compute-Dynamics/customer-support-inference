"""Extract Python's active compute intervals and align them with benchmark marks."""
import argparse
import csv
import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("toc", type=Path)
    parser.add_argument("intervals", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    toc = ET.parse(args.toc)
    start_date = toc.findtext(".//run/info/summary/start-date")
    trace_origin = datetime.fromisoformat(start_date).timestamp()
    pid = toc.find(".//run/info/target/process").get("pid")
    gpu = ET.parse(args.intervals)
    by_id = {node.get("id"): node for node in gpu.iter() if node.get("id")}

    def deref(node):
        return by_id.get(node.get("ref"), node)

    intervals = []
    for row in gpu.iter("row"):
        if deref(row[10]).findtext("pid") != pid:
            continue
        if deref(row[2]).text != "Compute" or deref(row[7]).text != "Active":
            continue
        start = int(deref(row[0]).text)
        duration = int(deref(row[1]).text)
        intervals.append((start, start + duration))

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "gpu-compute-intervals.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(("start_ns", "end_ns"))
        writer.writerows(sorted(intervals))

    requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    result = []
    for request in requests:
        if request["phase"] != "measured":
            continue
        start = request["wall_start_unix"] - trace_origin
        first_ms = request["marks"][0][1]
        last_ms = request["marks"][-2][1]
        left = round(start * 1e9 + first_ms * 1e6)
        right = round(start * 1e9 + last_ms * 1e6)
        clipped = sorted((max(a, left), min(b, right)) for a, b in intervals if a < right and b > left)
        gpu_busy = 0
        covered_until = left
        for a, b in clipped:
            gpu_busy += max(0, b - max(a, covered_until))
            covered_until = max(covered_until, b)
        result.append({
            "length": request["length"],
            "ttft_ms": request["ttft_ms"],
            "prefill_window_ms": last_ms - first_ms,
            "gpu_compute_active_ms": gpu_busy / 1e6,
            "gpu_compute_active_fraction": gpu_busy / (right - left),
            "intersecting_gpu_intervals": len(clipped),
        })
    (args.out / "gpu-summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
