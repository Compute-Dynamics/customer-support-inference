"""Measure request bursts and fixed in-flight load against local MLX HTTP streaming."""

import argparse
import concurrent.futures as futures
import http.client
import json
import random
import threading
import time
from pathlib import Path

import numpy as np

from customer_support_inference.benchmarks.classification_data import digest, read_rows, words
from customer_support_inference.benchmarks.ticket_classification import MAX_TOKENS, MODEL_ID, messages, parse_label

ROOT = Path("experiments/level-2-real-world-workloads")
ROUTING = ROOT / "ticket-classification"
STUDY = ROOT / "concurrency-scaling"
LEVELS = (1, 2, 4, 8)
SEED = 8051


def workload(data):
    path = ROUTING / "boundary-manifest.json"
    manifest = json.loads(path.read_text())
    if digest(data) != manifest["sha256"]:
        raise ValueError("Expected the pinned Bitext CSV")
    rows = read_rows("bitext", data)
    indexes = sorted(manifest["split_indexes"]["test"], key=lambda i: (len(words(rows[i]["text"])), i))
    rng = random.Random(SEED)
    quartile = len(indexes) // 4
    cases = {}
    local_path = ROUTING / "runs/20261207-211647/requests.jsonl"
    local = {
        row["row"]: row for line in local_path.read_text().splitlines()
        if (row := json.loads(line))["phase"] == "measured" and row["variant"] == "boundary"
    }
    for band, pool in (("short", indexes[:quartile]), ("long", indexes[-quartile:])):
        for index in rng.sample(pool, 16):
            row = rows[index]
            expected = local[index]
            if expected["gold"] != row["label"]:
                raise ValueError(f"Local reference disagrees with Bitext on row {index}")
            cases[index] = {
                "row": index, "band": band, "ticket_words": len(words(row["text"])),
                "gold": row["label"], "local_label": expected["prediction"],
                "local_prompt_tokens": expected["prompt_tokens"],
                "payload": {
                    "messages": messages(row["text"], manifest["labels"], "boundary"),
                    "model": MODEL_ID, "stream": True, "stream_options": {"include_usage": True},
                    "temperature": 0.0, "max_tokens": MAX_TOKENS,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            }
    return manifest["labels"], cases, {
        "dataset_sha256": manifest["sha256"], "manifest_sha256": digest(path),
        "local_reference_sha256": digest(local_path),
    }


class TimedConnection(http.client.HTTPConnection):
    def endheaders(self, message_body=None, *, encode_chunked=False):
        self.write_start_ns = time.perf_counter_ns()
        super().endheaders(message_body, encode_chunked=encode_chunked)
        self.sent_ns = time.perf_counter_ns()


def read_stream(response, labels):
    chunks = []
    first = decision = None
    response_id = finish = None
    usage = {}
    saw_done = False
    prediction = None
    for line in response:
        now = time.perf_counter_ns()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            saw_done = True
            break
        event = json.loads(payload)
        response_id = event.get("id", response_id)
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            content = (choice.get("delta") or {}).get("content")
            if content:
                if first is None:
                    first = now
                chunks.append(content)
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
                prediction = parse_label("".join(chunks), labels, finish)
                decision = time.perf_counter_ns()
    if not saw_done or decision is None:
        raise ValueError("Incomplete SSE stream")
    return {
        "first_content_ns": first, "decision_ns": decision, "response_id": response_id,
        "output": "".join(chunks), "finish_reason": finish, "prediction": prediction,
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
    }


def request(port, case, labels, timeout, gate=None, wave=None):
    info = {key: value for key, value in case.items() if key != "payload"}
    body = json.dumps(case["payload"]).encode()
    connection = TimedConnection("127.0.0.1", port, timeout=timeout)
    if gate:
        # Prepare sockets before the send barrier. Connecting after it can create
        # a burst of handshakes instead of a burst of requests.
        info["connect_start_ns"] = time.perf_counter_ns()
        try:
            connection.connect()
        except OSError as error:
            info["error"] = type(error).__name__
        info["connect_end_ns"] = time.perf_counter_ns()
        gate.wait()
    start = time.perf_counter_ns()
    info.update(wave=wave, start_ns=start, error=info.get("error"))
    try:
        if info["error"]:
            return info
        if gate is None:
            info["connect_start_ns"] = time.perf_counter_ns()
            connection.connect()
            info["connect_end_ns"] = time.perf_counter_ns()
        connection.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        info["http_status"] = response.status
        if response.status != 200:
            info["error"] = f"HTTP {response.status}"
        else:
            info.update(read_stream(response, labels))
    except (OSError, ValueError, http.client.HTTPException) as error:
        info["error"] = type(error).__name__
    finally:
        info.update(
            write_start_ns=getattr(connection, "write_start_ns", None),
            sent_ns=getattr(connection, "sent_ns", None),
            end_ns=time.perf_counter_ns(),
        )
        connection.close()
    return info


def cell(port, cases, labels, mode, concurrency, timeout):
    with futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        if mode == "burst":
            for start in range(0, len(cases), concurrency):
                wave = cases[start:start + concurrency]
                release = []
                gate = threading.Barrier(len(wave) + 1, action=lambda: release.append(time.perf_counter_ns()))
                pending = [pool.submit(request, port, case, labels, timeout, gate, start // concurrency) for case in wave]
                gate.wait()
                failed = False
                for work in futures.as_completed(pending):
                    result = work.result()
                    failed |= result["error"] is not None
                    yield {**result, "wave_release_ns": release[0]}
                if failed:
                    return
        else:
            remaining = iter(cases)
            gate = threading.Barrier(concurrency + 1)
            pending = {pool.submit(request, port, next(remaining), labels, timeout, gate) for _ in range(concurrency)}
            gate.wait()
            while pending:
                done, pending = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
                for work in done:
                    result = work.result()
                    if not result["error"]:
                        case = next(remaining, None)
                        if case:
                            pending.add(pool.submit(request, port, case, labels, timeout))
                    yield result
                    if result["error"]:
                        yield from (other.result() for other in futures.as_completed(pending))
                        return


def percentiles(values):
    return {f"p{q}": float(np.percentile(values, q)) for q in (50, 95)} if values else {}


def summarize(rows, mode):
    ok = [r for r in rows if not r["error"]]
    groups = {}
    for row in rows:
        groups.setdefault(row["wave"], []).append(row)
    intervals = [(max(r["end_ns"] for r in group) - min(r["start_ns"] for r in group)) / 1e9
                 for group in groups.values()]
    seconds = sum(intervals)
    correct = sum(row["gold"] == row["prediction"] for row in ok)
    return {
        "attempts": len(rows), "completed": len(ok), "correct": correct,
        "invalid": sum(r["prediction"] is None for r in ok),
        "errors": len(rows) - len(ok), "window_s": seconds,
        "completed_per_s": len(ok) / seconds,
        "correct_per_s": correct / seconds,
        "output_tokens_per_s": sum(r["output_tokens"] for r in ok) / seconds
        if all(r.get("output_tokens") is not None for r in ok) else None,
        "decision_ms": percentiles([(r["decision_ns"] - r["start_ns"]) / 1e6 for r in ok]),
        "ttft_text_ms": percentiles([(r["first_content_ns"] - r["start_ns"]) / 1e6
                                     for r in ok if r["first_content_ns"] is not None]),
        "max_cached_tokens": max((r.get("cached_tokens") or 0 for r in ok), default=0),
        **({"wave_send_spread_ms": percentiles([
            (max(sent) - min(sent)) / 1e6 for group in groups.values()
            if (sent := [r["sent_ns"] for r in group if r["sent_ns"] is not None])
        ]), "wave_completion_ms": percentiles([
            (max(r["end_ns"] for r in group) - group[0]["wave_release_ns"]) / 1e6
            for group in groups.values()
        ])} if mode == "burst" else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--port", type=int, default=18764)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--pilot-file", type=Path)
    parser.add_argument("--pilot-count", type=int, default=4)
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    labels, cases, provenance = workload(args.data)
    if args.pilot_file:
        if not 1 <= args.pilot_count <= len(cases):
            parser.error("--pilot-count must fit the measured workload")
        args.pilot_file.write_text("".join(
            json.dumps(case["payload"]) + "\n" for case in list(cases.values())[:args.pilot_count]
        ))
        return
    args.out.mkdir(parents=True, exist_ok=False)
    config = {
        **provenance, "seed": SEED, "model": MODEL_ID,
        "labels": labels, "levels": LEVELS, "blocks": args.blocks, "timeout_s": args.timeout,
        "cases": [{k: v for k, v in case.items() if k != "payload"} for case in cases.values()],
        "prompt_variant": "boundary",
        "connections": "prepare initial sockets before send barrier",
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    parity = []
    summaries = []
    rng = random.Random(SEED)
    conditions = [(mode, c) for mode in ("burst", "sustained") for c in LEVELS]
    with (args.out / "requests.jsonl").open("w") as stream:
        def record(row):
            stream.write(json.dumps(row) + "\n")
            stream.flush()

        warmup = request(args.port, next(iter(cases.values())), labels, args.timeout)
        record({**warmup, "phase": "warmup"})
        if warmup["error"]:
            raise RuntimeError(f"Warm-up failed: {warmup['error']}")
        for case in cases.values():
            row = request(args.port, case, labels, args.timeout)
            record({**row, "phase": "parity"})
            if row["error"] or row["prompt_tokens"] != case["local_prompt_tokens"]:
                raise RuntimeError(f"HTTP parity failed for row {case['row']}: {row['error']}")
            parity.append(row)
        for block in range(args.blocks):
            order = list(cases.values())
            rng.shuffle(order)
            rng.shuffle(conditions)
            for mode, concurrency in conditions:
                rows = []
                for row in cell(args.port, order, labels, mode, concurrency, args.timeout):
                    rows.append(row)
                    record({**row, "phase": "measured", "block": block, "mode": mode, "concurrency": concurrency})
                entry = {"mode": mode, "concurrency": concurrency, "block": block, **summarize(rows, mode)}
                summaries.append(entry)
                print(json.dumps(entry), flush=True)
                if entry["errors"]:
                    (args.out / "summary.json").write_text(json.dumps(
                        {"status": "incomplete", "first_failed_cell": entry, "cells": summaries}, indent=2
                    ) + "\n")
                    return
    summary = {
        "status": "complete", "cells": summaries, "parity_cases": len(parity),
        "parity_label_matches": sum(row["prediction"] == row["local_label"] for row in parity),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
