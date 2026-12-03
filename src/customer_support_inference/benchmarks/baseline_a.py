"""Baseline A — single-request latency stability.

Same prompt, concurrency 1, model loaded once. Warm-up requests are recorded
(phase="warmup") but excluded from the summary statistics, so the warm-up
effect can be analysed separately.

Usage:
    uv run python -m customer_support_inference.benchmarks.baseline_a
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

from customer_support_inference.backends.mlx_backend import MLXBackend

MODEL_ID = "mlx-community/Qwen3-4B-4bit"
EXPECTED = "billing"
MESSAGES = [
    {
        "role": "user",
        "content": (
            "Classify the following customer ticket.\n"
            "Available categories: billing, technical, refund, delivery, other.\n"
            "Return only the category name.\n\n"
            "Ticket: I was charged twice for my order."
        ),
    }
]

METRICS = ["ttft_ms", "e2e_ms", "prefill_ms", "ttft_overhead_ms", "decode_ms", "peak_memory_gb"]


def _sh(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return None


def capture_env(backend: MLXBackend) -> dict:
    root = Path(__file__).resolve().parents[3]
    git_status = _sh(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"])
    return {
        "chip": _sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "memory_gb": int(_sh(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30,
        "perf_cores": _sh(["sysctl", "-n", "hw.perflevel0.physicalcpu"]),
        "eff_cores": _sh(["sysctl", "-n", "hw.perflevel1.physicalcpu"]),
        "macos": platform.mac_ver()[0],
        "python": sys.version.split()[0],
        "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"),
        "model_id": backend.model_id,
        "model_revision": backend.model_revision(),
        "model_load_s": backend.load_time_s,
        "power_source": (_sh(["pmset", "-g", "batt"]) or "").split("\n")[0],
        "low_power_mode": _sh(["sh", "-c", "pmset -g | grep -i lowpowermode"]),
        "git_commit": _sh(["git", "-C", str(root), "rev-parse", "--short", "HEAD"]),
        "git_dirty": bool(git_status),
    }


def describe(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    mean = float(a.mean())
    std = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    median = float(np.median(a))
    mad = float(np.median(np.abs(a - median)))
    # Robust outliers: > 3 scaled MADs from the median.
    threshold = 3 * 1.4826 * mad
    outliers = int(np.sum(np.abs(a - median) > threshold)) if mad > 0 else 0
    return {
        "n": len(a),
        "mean": mean,
        "std": std,
        "cv_pct": 100 * std / mean if mean else None,
        "min": float(a.min()),
        "p50": median,
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
        "mad": mad,
        "outliers_3mad": outliers,
    }


def row(phase: str, i: int, r) -> dict:
    d = r.to_dict()
    d["ttft_overhead_ms"] = d["ttft_ms"] - d["prefill_ms"]
    d["correct"] = d["text"].lower() == EXPECTED
    return {"phase": phase, "index": i, **d}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--out", type=Path, default=Path("experiments/inference-baseline/baseline-a/runs"))
    args = p.parse_args()

    backend = MLXBackend(MODEL_ID)
    print(f"Loading {MODEL_ID} ...")
    backend.load()
    prompt = backend.build_prompt(MESSAGES, enable_thinking=False)

    run_dir = args.out / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    env = capture_env(backend)
    config = {
        "benchmark": "baseline_a",
        "backend": backend.name,
        "model_id": MODEL_ID,
        "enable_thinking": False,
        "max_tokens": args.max_tokens,
        "concurrency": 1,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "expected_output": EXPECTED,
        "sampling": "mlx-lm default (greedy, temp=0)",
        "messages": MESSAGES,
        "prompt": prompt,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    (run_dir / "env.json").write_text(json.dumps(env, indent=2))

    rows: list[dict] = []
    with (run_dir / "requests.jsonl").open("w") as f:
        for phase, n in (("warmup", args.warmup), ("measured", args.iterations)):
            for i in range(n):
                r = row(phase, i, backend.generate(prompt, args.max_tokens))
                rows.append(r)
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(
                    f"[{phase:8s} {i:3d}] ttft={r['ttft_ms']:7.1f} ms  "
                    f"e2e={r['e2e_ms']:7.1f} ms  out={r['text']!r}"
                )

    measured = [r for r in rows if r["phase"] == "measured"]
    warmup = [r for r in rows if r["phase"] == "warmup"]
    k = min(10, len(measured) // 2)
    summary = {
        "stats": {m: describe([r[m] for r in measured]) for m in METRICS},
        "warmup": [{m: r[m] for m in ("index", "ttft_ms", "e2e_ms", "prefill_ms")} for r in warmup],
        "drift_ttft_ms": {
            f"first_{k}_mean": float(np.mean([r["ttft_ms"] for r in measured[:k]])),
            f"last_{k}_mean": float(np.mean([r["ttft_ms"] for r in measured[-k:]])),
        },
        "accuracy": sum(r["correct"] for r in measured) / len(measured),
        "distinct_outputs": sorted({r["text"] for r in measured}),
        "prompt_tokens": sorted({r["prompt_tokens"] for r in measured}),
        "generation_tokens": sorted({r["generation_tokens"] for r in measured}),
        "finish_reasons": sorted({str(r["finish_reason"]) for r in measured}),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nResults: {run_dir}")
    print(f"{'metric':18s} {'mean':>9s} {'std':>8s} {'cv%':>6s} {'p50':>9s} {'p95':>9s} {'p99':>9s} {'max':>9s} {'out':>4s}")
    for m, s in summary["stats"].items():
        print(
            f"{m:18s} {s['mean']:9.2f} {s['std']:8.2f} {s['cv_pct'] or 0:6.2f} "
            f"{s['p50']:9.2f} {s['p95']:9.2f} {s['p99']:9.2f} {s['max']:9.2f} {s['outliers_3mad']:4d}"
        )
    print("warm-up TTFT (ms):", [round(w["ttft_ms"], 1) for w in summary["warmup"]])
    print("drift TTFT:", {k_: round(v, 1) for k_, v in summary["drift_ttft_ms"].items()})
    print("accuracy:", summary["accuracy"], "outputs:", summary["distinct_outputs"])


if __name__ == "__main__":
    main()
