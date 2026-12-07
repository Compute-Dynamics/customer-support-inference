"""Summarize pre-first-token events for the benchmark PID in an xctrace export."""

import argparse
import collections
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path


def union_ms(intervals):
    total = end = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total / 1e6


def analyze(xml_path, run):
    pid = json.loads((run / "env.json").read_text())["pid"]
    xml = ET.parse(xml_path)
    identifiers = {e.get("id"): e for e in xml.iter() if e.get("id")}
    rows = []
    for row in xml.iter("row"):
        cells = [identifiers[c.get("ref")] if c.get("ref") else c for c in row]
        process = next((c.get("fmt", "") for c in cells if c.tag == "process"), "")
        if re.search(rf"\({pid}\)$", process):
            rows.append(cells)

    def text(cells, tag, default=None):
        return next((c.text for c in cells if c.tag == tag), default)

    markers = collections.defaultdict(dict)
    for cells in rows:
        if text(cells, "subsystem") == "customer_support_inference":
            name = text(cells, "signpost-name")
            if name in {"MLX request", "MLX first token"}:
                metadata = next(c.get("fmt", "") for c in cells if c.tag == "os-log-metadata")
                match = re.fullmatch(r"request=\s*(\d+)", metadata)
                if match is None:
                    raise ValueError(f"Unexpected MLX request signpost metadata: {metadata!r}")
                request = int(match.group(1))
                markers[request][text(cells, "event-type")] = int(text(cells, "event-time"))
    if set(markers) != {1, 2}:
        raise ValueError(f"Expected two marked MLX requests, got {dict(markers)}")

    results = {}
    for request, markers_ns in sorted(markers.items()):
        begin, first, end = (markers_ns[key] for key in ("Begin", "Event", "End"))
        if not begin < first < end:
            raise ValueError(f"Invalid signpost order for request {request}")
        intervals = collections.defaultdict(list)
        counts = collections.Counter()
        compiled_signposts = set()
        driver_operations = collections.defaultdict(list)
        for cells in rows:
            start = text(cells, "start-time")
            duration = text(cells, "duration")
            if start is not None and duration is not None:
                low, high = max(begin, int(start)), min(first, int(start) + int(duration))
                if low < high:
                    kind = next((kind for tag, kind in (
                        ("shader-compiler-name", "shader_compiler"),
                        ("gpu-channel-name", "gpu_execution"),
                        ("gpu-driver-name", "metal_driver"),
                    ) if any(c.tag == tag for c in cells)), None)
                    if kind and (kind != "gpu_execution" or text(cells, "gpu-state") == "Active"):
                        intervals[kind].append((low, high))
                    if kind == "metal_driver":
                        operation = " / ".join(c.text for c in cells if c.tag == "gpu-driver-name")
                        driver_operations[operation].append((low, high))
            sample = text(cells, "sample-time")
            if sample is not None and begin <= int(sample) < first:
                counts["cpu_samples"] += 1
            event_time = text(cells, "event-time")
            if event_time is not None and begin <= int(event_time) < first:
                if text(cells, "signpost-name") == "FunctionCompiled":
                    compiled_signposts.add(event_time)

        results[request] = {
            "markers_ns": markers_ns,
            "ttft_signpost_ms": (first - begin) / 1e6,
            **{kind: {"count": len(intervals[kind]), "union_ms": union_ms(intervals[kind])}
               for kind in ("shader_compiler", "gpu_execution", "metal_driver")},
            "metal_driver_operations": dict(sorted(
                ((name, union_ms(spans)) for name, spans in driver_operations.items()),
                key=lambda entry: entry[1],
                reverse=True,
            )[:5]),
            "cpu_samples": counts["cpu_samples"],
            "function_compiled_signposts": len(compiled_signposts),
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.xml, args.run), indent=2))
