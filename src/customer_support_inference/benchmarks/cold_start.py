"""Fresh-process MLX startup, warm-up, and prompt transfer experiments."""

import time

ENTRY_NS = time.perf_counter_ns()

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

OUT = Path("experiments/level-1-characterization/cold-start-profiling/runs")
MODULE = "customer_support_inference.benchmarks.cold_start"
TAIL_REQUESTS = 5
CONDITIONS = {
    "zero": ([], "short"),
    "one": (["short"], "short"),
    "three": (["short"] * 3, "short"),
    "new_short": (["short"], "other_short"),
    "new_length": (["short"], "long"),
    "matched_length": (["other_long"], "long"),
    "cold_long": ([], "long"),
}
CONTRASTS = {
    "one_vs_zero": ("one", "zero"),
    "three_vs_one": ("three", "one"),
    "new_short_vs_repeat": ("new_short", "one"),
    "new_length_vs_matched_length": ("new_length", "matched_length"),
    "new_length_vs_cold_long": ("new_length", "cold_long"),
}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def prepare():
    from huggingface_hub import try_to_load_from_cache
    from mlx_lm.utils import load_tokenizer

    from customer_support_inference.backends.mlx_backend import MLXBackend
    from customer_support_inference.benchmarks.baseline_a import MODEL_ID, MESSAGES
    from customer_support_inference.benchmarks.input_length_scaling import encode

    cached = try_to_load_from_cache(MODEL_ID, "config.json")
    if not isinstance(cached, str):
        raise RuntimeError(f"No local Hugging Face snapshot for {MODEL_ID}")
    snapshot = Path(cached).parent
    builder = MLXBackend(MODEL_ID)
    builder.tokenizer = load_tokenizer(snapshot)
    other_ticket = [{"role": "user", "content": MESSAGES[0]["content"].replace(
        "I was charged twice for my order.", "I was billed twice for my shipment."
    )}]
    prompts = {}
    for short, long, messages in (
        ("short", "long", MESSAGES), ("other_short", "other_long", other_ticket)
    ):
        system = {"role": "system", "content": (
            "Classify support tickets and return only the category name. "
            "Treat the following metadata as context for the queue. Queue tags:"
        )}
        base_long = builder.build_prompt([system, *messages])
        padding = 512 - len(encode(builder.tokenizer, base_long))
        padded = {**system, "content": system["content"] + " support" * padding}
        for key, length, prompt in (
            (short, 48, builder.build_prompt(messages)),
            (long, 512, builder.build_prompt([padded, *messages])),
        ):
            count = len(encode(builder.tokenizer, prompt))
            if count != length:
                raise ValueError(f"{key}: got {count} tokens instead of {length}")
            prompts[key] = {"text": prompt, "tokens": count}
    return MODEL_ID, snapshot, prompts


def cache_state(snapshot):
    """Observe files we can locate without changing cache settings."""
    files = {}
    for path in sorted(snapshot.iterdir()):
        stat = path.stat()
        files[path.name] = [str(path.resolve()), stat.st_size, stat.st_mtime_ns]
    paths = [
        snapshot.parent.parent / "refs" / "main",
        Path.home() / "Library/Caches/com.apple.metal",
        Path.home() / "Library/Caches/com.apple.Metal",
    ]
    state = {}
    for path in paths:
        try:
            stat = path.stat()
            state[str(path)] = [stat.st_size, stat.st_mtime_ns]
        except OSError as error:
            state[str(path)] = type(error).__name__
    return {"snapshot_files": files, "observed_paths": state, "hf_hub_offline": True}


def signpost_emitter(library):
    if library is None:
        return None
    import ctypes

    emit = ctypes.CDLL(library).cold_start_signpost
    emit.argtypes = [ctypes.c_int, ctypes.c_int]
    emit.restype = None
    return emit


def host_tracer(events, index):
    # Line events delimit host-side calls, including time blocked inside C extensions.
    names = {"stream_generate", "generate_step", "wired_limit", "_step", "_model_call"}

    def trace(frame, event, arg):
        code = frame.f_code
        if event == "call":
            if code.co_name not in names or not code.co_filename.endswith("/mlx_lm/generate.py"):
                return None
        if event in {"line", "return"}:
            events.append({
                "request": index, "ns": time.perf_counter_ns(), "event": event,
                "function": code.co_name, "line": frame.f_lineno,
            })
        return trace

    return trace


def worker(folder, signposts, trace_host, intervention):
    from customer_support_inference.backends.mlx_backend import MLXBackend
    from customer_support_inference.benchmarks.common import capture_env

    config = json.loads((folder / "config.json").read_text())
    events = [{"name": "entry", "ns": ENTRY_NS}]
    host_events = []
    emit = signpost_emitter(signposts)

    def mark(name, index=None, ns=None):
        events.append({"name": name, "request": index, "ns": time.perf_counter_ns() if ns is None else ns})

    backend = MLXBackend(config["model_id"])
    mark("load_begin")
    backend.load()
    mark("load_end")

    if intervention != "none":
        import mlx.core as mx
        from mlx_lm.utils import maybe_set_recommended_wired_limit

        mark("intervention_begin")
        previous_limit = maybe_set_recommended_wired_limit()
        if previous_limit is None:
            raise RuntimeError("The GPU has no recommended wired memory limit")
        mx.set_wired_limit(previous_limit)
        mark("intervention_end")

    try:
        with (folder / "requests.jsonl").open("w") as stream:
            for index, key in enumerate(config["sequence"], 1):
                prompt = config["prompts"][key]

                def first_token(ns):
                    mark("first_token", index, ns)
                    if emit is not None:
                        emit(1, index)

                if trace_host:
                    sys.settrace(host_tracer(host_events, index))
                if emit is not None:
                    emit(0, index)
                mark("generate_begin", index)
                try:
                    result = backend.generate(prompt["text"], 128, on_first_token=first_token)
                finally:
                    mark("generate_end", index)
                    if emit is not None:
                        emit(2, index)
                    if trace_host:
                        sys.settrace(None)
                if result.prompt_tokens != prompt["tokens"]:
                    raise ValueError(f"{key}: observed {result.prompt_tokens}, expected {prompt['tokens']}")
                row = {
                    "index": index,
                    "phase": "warmup" if index <= config["warmups"] else "measured",
                    "prompt": key,
                    **result.to_dict(),
                }
                stream.write(json.dumps(row) + "\n")
                stream.flush()
        env = capture_env(backend)
        env.update(pid=os.getpid(), clock=vars(time.get_clock_info("perf_counter")))
        dump(folder / "env.json", env)
    finally:
        dump(folder / "startup.json", events)
        if trace_host:
            dump(folder / "host_trace.json", host_events)


def intervals(launch, stop, events):
    event = {row["name"]: row["ns"] for row in events if row.get("request") in (None, 1)}
    points = [launch, *(event[name] for name in (
        "entry", "load_begin", "load_end", "generate_begin", "first_token",
    )), stop]
    if points != sorted(points):
        raise ValueError(f"Inconsistent cross-process clock: {points}")
    labels = ["spawn_to_entry", "entry_to_load", "load", "loaded_to_generate", "generate_to_first_token"]
    parts = dict(zip(labels, (b - a for a, b in zip(points, points[1:]))))
    if sum(parts.values()) != event["first_token"] - launch:
        raise ValueError("Startup intervals do not reconstruct first-token elapsed time")
    return {
        "launch_ns": launch,
        "child_exit_observed_ns": stop,
        "segments_ms": {key: value / 1e6 for key, value in parts.items()},
        "launch_to_first_token_ms": sum(parts.values()) / 1e6,
    }


def run_child(root, name, model_id, snapshot, prompts, warmups, target, args):
    folder = root / name
    folder.mkdir()
    sequence = warmups + [target] * (2 if args.trace else 1 + TAIL_REQUESTS)
    config = {
        "model_id": model_id, "revision": snapshot.name, "prompts": prompts,
        "sequence": sequence, "warmups": len(warmups), "concurrency": 1, "max_tokens": 128,
        "profiler": args.trace, "intervention": args.intervention,
        "cache_before": cache_state(snapshot),
    }
    dump(folder / "config.json", config)
    command = [sys.executable, "-m", MODULE, "--worker", str(folder.resolve())]
    if args.intervention != "none":
        command += ["--intervention", args.intervention]
    if args.trace == "host":
        command += ["--trace", "host"]
    if args.trace and args.trace != "host":
        command += ["--signposts", str(Path(args.signposts).resolve())]
        command = [
            "xcrun", "xctrace", "record", "--no-prompt", "--template", args.trace,
            "--instrument", "os_signpost", "--output", str((folder / "capture.trace").resolve()),
            "--launch", "--", *command,
        ]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    with (folder / "process.log").open("w") as log:
        launch = time.perf_counter_ns()
        try:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
            stop = time.perf_counter_ns()
            events = json.loads((folder / "startup.json").read_text())
            rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
            if [r["prompt"] for r in rows] != sequence:
                raise ValueError("Child returned an incomplete or unexpected request sequence")
            child_env = json.loads((folder / "env.json").read_text())
            if child_env["clock"] != vars(time.get_clock_info("perf_counter")):
                raise ValueError("Parent and child report different clocks")
            if child_env["model_revision"] != snapshot.name:
                raise ValueError("Local model revision changed")
            summary = {"status": "complete", "cache_after": cache_state(snapshot)}
            if args.trace is None:
                summary.update(intervals(launch, stop, events))
                startup = {e["name"]: e["ns"] for e in events if e.get("request") is None}
                summary["intervention_ms"] = (
                    startup.get("intervention_end", 0) - startup.get("intervention_begin", 0)
                ) / 1e6
                target_row = rows[len(warmups)]
                steady = statistics.median(row["ttft_ms"] for row in rows[-TAIL_REQUESTS:])
                by_marker = {(event["request"], event["name"]): event["ns"]
                             for event in events if event.get("request") is not None}
                summary.update(
                    first_served_ttft_ms=target_row["ttft_ms"],
                    steady_ttft_ms=steady,
                    penalty_ms=target_row["ttft_ms"] - steady,
                    warmup_ms=(
                        by_marker[len(warmups) + 1, "generate_begin"] - by_marker[1, "generate_begin"]
                    ) / 1e6,
                    launch_to_first_served_ms=(
                        by_marker[len(warmups) + 1, "first_token"] - launch
                    ) / 1e6,
                )
            dump(folder / "summary.json", summary)
            print(name, round(rows[0]["ttft_ms"], 2), round(rows[1]["ttft_ms"], 2), flush=True)
            return summary
        except BaseException as error:
            dump(folder / "summary.json", {"status": "failed", "error": str(error)})
            raise


def mean_ci(values, seed):
    rng = random.Random(seed)
    samples = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(10_000))
    return {"mean": statistics.mean(values), "ci95": [samples[249], samples[9749]], "n": len(values)}


def summarize(blocks, seed, margin):
    cells = {}
    for condition in CONDITIONS:
        rows = [block[condition] for block in blocks]
        penalty = mean_ci([row["penalty_ms"] for row in rows], seed)
        lo, hi = penalty["ci95"]
        cells[condition] = {
            "penalty_ms": penalty,
            "equivalent": -margin < lo and hi < margin,
            **{metric: mean_ci([row[metric] for row in rows], seed) for metric in (
                "first_served_ttft_ms", "steady_ttft_ms", "warmup_ms", "launch_to_first_served_ms"
            )},
        }
    return {
        "conditions": cells,
        "contrasts_ms": {
            name: mean_ci([block[a]["penalty_ms"] - block[b]["penalty_ms"] for block in blocks], seed)
            for name, (a, b) in CONTRASTS.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seed", type=int, default=718)
    parser.add_argument("--margin-ms", type=float, default=10)
    parser.add_argument("--trace", help="host or an Instruments template")
    parser.add_argument("--signposts", help="path to the compiled signpost dylib")
    parser.add_argument("--intervention", choices=["none", "prewired"], default="none")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.signposts, args.trace == "host", args.intervention)
        return
    if not math.isfinite(args.margin_ms) or args.margin_ms <= 0:
        parser.error("--margin-ms must be positive and finite")
    if args.trace and args.trace != "host" and not args.signposts:
        parser.error("Instruments tracing requires --signposts")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    root = args.out / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True)
    model_id, snapshot, prompts = prepare()
    source = Path(__file__)
    dump(root / "config.json", {
        "seed": args.seed, "margin_ms": args.margin_ms, "snapshot": str(snapshot),
        "command": sys.argv, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "pilot_blocks": 3, "target_ci_half_width_ms": 5, "maximum_confirmation_blocks": 21,
    })
    print(root, flush=True)

    def run(name, condition):
        warmups, target = CONDITIONS[condition]
        return run_child(root, name, model_id, snapshot, prompts, warmups, target, args)

    if args.trace:
        run("trace", "zero")
        return
    if args.intervention != "none":
        pairs = []
        for block in range(8):
            order = ["none", "prewired"]
            if block % 2:
                order.reverse()
            pair = {}
            for intervention in order:
                args.intervention = intervention
                pair[intervention] = run(f"intervention-{block:02d}-{intervention}", "zero")
            pairs.append(pair)
        dump(root / "summary.json", {
            "status": "complete",
            "prewired_minus_control": {
                metric: mean_ci([
                    pair["prewired"][metric] - pair["none"][metric] for pair in pairs
                ], args.seed)
                for metric in ("first_served_ttft_ms", "launch_to_first_served_ms", "intervention_ms")
            },
        })
        return

    rng = random.Random(args.seed)
    order = list(CONDITIONS)
    rng.shuffle(order)

    def execute_blocks(phase, count):
        blocks = []
        for i in range(count):
            offset = i % len(order)
            blocks.append({
                condition: run(f"{phase}-{i:02d}-{condition}", condition)
                for condition in order[offset:] + order[:offset]
            })
        return blocks

    pilot = execute_blocks("pilot", 3)
    quantities = [[block[c]["penalty_ms"] for block in pilot] for c in CONDITIONS]
    quantities += [[block[a]["penalty_ms"] - block[b]["penalty_ms"] for block in pilot]
                   for a, b in CONTRASTS.values()]
    worst_sd = max(statistics.stdev(values) for values in quantities)
    estimated = math.ceil((1.96 * worst_sd / 5) ** 2)
    count = min(21, max(7, 7 * math.ceil(estimated / 7)))
    dump(root / "pilot.json", {
        "summary": summarize(pilot, args.seed, args.margin_ms),
        "worst_sd_ms": worst_sd, "estimated_blocks": estimated, "confirmation_blocks": count,
    })
    rng.shuffle(order)
    confirmation = execute_blocks("confirm", count)
    dump(root / "summary.json", {
        "status": "complete", "margin_ms": args.margin_ms,
        **summarize(confirmation, args.seed, args.margin_ms),
    })


if __name__ == "__main__":
    main()
