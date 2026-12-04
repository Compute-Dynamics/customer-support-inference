"""Render input-length runs and paired block-bootstrap comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    rows = (json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines())
    return [r for r in rows if r["phase"] == "measured" and "error" not in r]


def by_block(rows, length, mode, size=2048):
    return {
        r["rep"]: r for r in rows
        if (r["length"], r["mode"], r["step_size"]) == (length, mode, size)
    }


def compare(left, right, key, *, ratio=False):
    """Estimate a ratio or difference of medians with jointly resampled blocks."""
    blocks = sorted(left.keys() & right.keys())
    if not blocks:
        return None
    pairs = np.array([(left[b][key], right[b][key]) for b in blocks])
    indices = np.random.default_rng(42).integers(len(blocks), size=(5000, len(blocks)))
    a, b = np.median(pairs[indices], axis=1).T
    a0, b0 = np.median(pairs, axis=0)
    samples = b / a if ratio else b - a
    return {
        "estimate": float(b0 / a0 if ratio else b0 - a0),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "blocks": len(blocks),
    }


def medians(rows, lengths, mode, key):
    return [float(np.median([r[key] for r in by_block(rows, length, mode).values()])) for length in lengths]


def analyze(rows, traced, key):
    lengths = sorted({r["length"] for r in rows})
    pairs = {}
    for length in lengths:
        if 2 * length in lengths:
            pairs[length] = {
                "ttft_ratio": compare(by_block(rows, length, traced), by_block(rows, 2 * length, traced), "ttft_ms", ratio=True),
                "prefill_ratio": compare(by_block(rows, length, traced), by_block(rows, 2 * length, traced), key, ratio=True),
            }
    fits = {}
    for mode, metric in ((traced, "ttft_ms"), (traced, key)):
        train = [n for n in (46, 128, 512, 2048, 8192) if by_block(rows, n, mode)]
        holdout = [n for n in (256, 1024, 4096) if by_block(rows, n, mode)]
        if len(train) < 2:
            continue
        b, a = np.polyfit(train, medians(rows, train, mode, metric), 1)
        fits[metric] = {
            "train": train, "intercept_ms": a, "slope_ms_per_token": b,
            "holdout": {
                n: {"observed_ms": y, "predicted_ms": a + b * n, "relative_error": (a + b * n - y) / y}
                for n, y in zip(holdout, medians(rows, holdout, mode, metric), strict=True)
            },
        }
    points = {}
    for length in lengths:
        blocks = list(by_block(rows, length, traced).values())
        if not blocks:
            continue
        points[length] = {
            metric: float(np.median([r[metric] for r in blocks]))
            for metric in ("ttft_ms", "prefill_ms", "prompt_tps", key, "tpot_ms", "peak_memory_gb")
        }
        points[length]["kv_allocated_bytes"] = int(np.median([r["kv_allocated_bytes"] for r in blocks]))
        measured_tokens = length - (traced == "callback")
        points[length]["prefill_tokens_per_s"] = 1000 * measured_tokens / points[length][key]
    return {"points": points, "doubling_ratios": pairs, "affine_fits": fits}



def pilot_analysis(rows):
    results = {}
    for length in sorted({r["length"] for r in rows}):
        text = by_block(rows, length, "text")
        variants = {}
        for mode in ("ids", "callback", "isolated"):
            other = by_block(rows, length, mode)
            shared = text.keys() & other.keys()
            variants[mode] = {
                "ttft_delta_ms": compare(text, other, "ttft_ms"),
                "ttft_ratio": compare(text, other, "ttft_ms", ratio=True),
                "matching_output_ids": sum(text[b]["output_ids"] == other[b]["output_ids"] for b in shared),
                "paired_blocks": len(shared),
            }
        results[length] = variants
    return results


def mechanism_analysis(rows):
    results = {}
    sizes = sorted({r["step_size"] for r in rows if r["mode"] == "text"})
    for size in sizes:
        for boundary in sizes:
            left, right = boundary + 1, boundary + 2
            results[f"{size}: {left} to {right}"] = compare(
                by_block(rows, left, "text", size), by_block(rows, right, "text", size), "ttft_ms"
            )
    if len(sizes) == 2:
        for boundary in sizes:
            jumps = {}
            for size in sizes:
                left = by_block(rows, boundary + 1, "text", size)
                right = by_block(rows, boundary + 2, "text", size)
                jumps[size] = {
                    b: {"jump_ms": right[b]["ttft_ms"] - left[b]["ttft_ms"]}
                    for b in left.keys() & right.keys()
                }
            control = next(size for size in sizes if size != boundary)
            results[f"extra_jump_at_step_{boundary}"] = compare(
                jumps[control], jumps[boundary], "jump_ms"
            )
    first = by_block(rows, 46, "first")
    whole = by_block(rows, 46, "whole")
    shared = first.keys() & whole.keys()
    results["whole_prompt_at_46"] = {
        "ttft_delta_ms": compare(first, whole, "ttft_ms"),
        "matching_output_ids": sum(first[b]["output_ids"] == whole[b]["output_ids"] for b in shared),
        "paired_blocks": len(shared),
    }
    return results

def main():
    from plot_style import BLUE, ORANGE, plt, save

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--mechanism", type=Path, action="append", default=[])
    parser.add_argument("--trace", choices=("callback", "isolated"), default="callback")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    key = "prefix_ms" if args.trace == "callback" else "isolated_prefill_ms"
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    results = {}
    if args.pilot:
        results["pilot"] = pilot_analysis(load(args.pilot))
    for path in args.mechanism:
        results[f"mechanism_{path.name}"] = mechanism_analysis(load(path))
    metrics = (
        (args.trace, "ttft_ms", "User TTFT (ms)"),
        (args.trace, key, "Measured prefill (ms)"),
        (args.trace, "throughput", "Measured prefill (tokens/s)"),
        (args.trace, "peak_memory_gb", "MLX peak active memory (GB)"),
        (args.trace, "tpot_ms", "Median decode interval (ms)"),
        (args.trace, "ttft_residual", "TTFT outside measured prefill (ms)"),
    )
    for index, path in enumerate(args.run):
        rows = load(path)
        results[path.name] = analyze(rows, args.trace, key)
        for ax, (mode, metric, ylabel) in zip(axes.flat, metrics):
            lengths = sorted({r["length"] for r in rows if r["mode"] == mode})
            if metric == "throughput":
                n_measured = np.array(lengths) - (args.trace == "callback")
                values = 1000 * n_measured / np.array(medians(rows, lengths, mode, key))
            elif metric == "ttft_residual":
                values = [
                    np.median([r["ttft_ms"] - r[key] for r in by_block(rows, length, mode).values()])
                    for length in lengths
                ]
            else:
                values = medians(rows, lengths, mode, metric)
            name = json.loads((path / "config.json").read_text())["stage"]
            color = (BLUE, ORANGE)[index % 2]
            ax.plot(
                lengths, values, "o-" if index == 0 else "s--",
                label=name, color=color, markersize=4,
                markerfacecolor=color if index == 0 else "white",
            )
            ax.set(xscale="log", xlabel="Input tokens (log scale)", title=ylabel)
            ticks = [n for n in (46, 128, 512, 2048, 8192) if n in lengths]
            if len(ticks) >= 2:
                ax.set_xticks(ticks, [f"{n:,}" for n in ticks])
            ax.axvline(2049, color="#a6a6a6", linestyle=":", linewidth=0.8)
    axes.flat[0].legend()
    save(figure, args.out, "scaling")
    (args.out / "analysis.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
