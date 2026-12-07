"""Render classification quality and latency from the paired test summary."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    variants = json.loads(args.summary.read_text())["variants"]
    reference, compact = (variants[key] for key in ("reference", "compact"))
    labels = sorted(reference["per_label"], key=lambda label: reference["per_label"][label]["recall"])

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1.35, 1]})
    positions = np.arange(len(labels))
    colors = ("#33658a", "#ba662d")
    for offset, result, name, color in zip((-0.15, 0.15), (reference, compact),
                                           ("Reference", "Compact"), colors, strict=True):
        left.scatter([100 * result["per_label"][label]["recall"] for label in labels],
                     positions + offset, label=name, color=color)
        latency = result["latency"]["decision_ms"]
        right.bar(np.arange(2) + offset, [latency["p50"], latency["p95"]], width=0.28, color=color)

    left.set(yticks=positions, yticklabels=labels, xlim=(-2, 102), xlabel="Recall (%)",
             title="Correct routing by category")
    left.invert_yaxis()
    left.legend(frameon=False, loc="lower left")
    right.set(xticks=[0, 1], xticklabels=["p50", "p95"], ylabel="Time to decision (ms)",
              title="Latency on the same tickets")
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    left.grid(axis="x", alpha=0.2)
    right.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
