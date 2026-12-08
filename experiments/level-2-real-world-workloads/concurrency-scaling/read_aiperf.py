"""Join AIPerf HTTP send events and raw response packets without exporting payloads."""

import argparse
import json
from pathlib import Path

from customer_support_inference.benchmarks.concurrency_scaling import summarize, workload
from customer_support_inference.benchmarks.ticket_classification import parse_label


def records(folder, name):
    return [json.loads(line) for line in (folder / name).read_text().splitlines()]


def read_pilot(folder, data, expected_count):
    labels, cases, _ = workload(data)
    by_ticket = {case["payload"]["messages"][1]["content"]: case for case in cases.values()}
    timing = {
        row["metadata"]["x_request_id"]: row["trace_data"]
        for row in records(folder, "profile_export.jsonl")
        if row["metadata"]["phase_kind"] == "profiling"
    }
    output = []
    for row in records(folder, "profile_export_raw.jsonl"):
        meta = row["metadata"]
        if meta["phase_kind"] != "profiling":
            continue
        if row["status"] != 200:
            raise ValueError(f"Pilot returned HTTP {row['status']}")
        trace = timing[meta["x_request_id"]]
        case = by_ticket[row["payload"]["messages"][1]["content"]]
        if row["payload"] != case["payload"]:
            raise ValueError("AIPerf changed the request payload")
        start = meta["request_start_ns"]
        text = []
        first = decision = first_progress = None
        done = False
        usage = {}
        for response in row["responses"]:
            now = start + response["perf_ns"] - row["start_perf_ns"]
            for packet in response["packets"]:
                if (packet["name"] == "comment" and packet["value"].startswith("keepalive")
                        and first_progress is None):
                    first_progress = now
                if packet["name"] != "data":
                    continue
                if packet["value"] == "[DONE]":
                    done = True
                    continue
                event = json.loads(packet["value"])
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    if content := choice.get("delta", {}).get("content"):
                        text.append(content)
                        if first is None:
                            first = now
                    if finish := choice.get("finish_reason"):
                        decision = now
                        prediction = parse_label("".join(text), labels, finish)
        if not done or decision is None:
            raise ValueError("AIPerf export lacks the completed label stream")
        output.append({
            "row": case["row"], "band": case["band"], "gold": case["gold"],
            "request_id": meta["x_request_id"], "wave": None, "error": None,
            "start_ns": start, "sent_ns": trace["request_send_end_ns"],
            "end_ns": meta["request_end_ns"], "decision_ns": decision, "first_content_ns": first,
            "first_progress_ns": first_progress,
            "output": "".join(text), "prediction": prediction, "finish_reason": finish,
            "prompt_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        })

    if len(output) != expected_count or len({row["row"] for row in output}) != expected_count:
        raise ValueError("AIPerf did not execute each expected ticket once")
    origin = min(row["start_ns"] for row in output)
    for row in output:
        for key in ("start_ns", "sent_ns", "end_ns", "decision_ns", "first_content_ns", "first_progress_ns"):
            if row[key] is not None:
                row[key] -= origin
    return {
        "aiperf_version": "0.14.0",
        "summary": summarize(output, "sustained"),
        "requests": sorted(output, key=lambda row: row["start_ns"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("count", type=int)
    args = parser.parse_args()
    print(json.dumps(read_pilot(args.artifacts, args.data, args.count), indent=2))
