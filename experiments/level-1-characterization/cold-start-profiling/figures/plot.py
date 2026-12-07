"""Plot the audited startup and the process-level warm-up estimates."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "runs" / "20261207-192905-895449"
startup = json.loads((RUN / "audit.json").read_text())["startup_ms"]
conditions = json.loads((RUN / "summary.json").read_text())["conditions"]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
segments = ["spawn_to_entry", "entry_to_load", "load", "loaded_to_generate", "generate_to_first_token"]
labels = ["Start Python", "Imports and setup", "Load model", "Prepare request", "Generate first token"]
left.barh(labels, [startup[name]["median"] for name in segments], color="#41744a")
left.invert_yaxis()
left.set(title="Where startup time goes", xlabel="Median duration (ms)")

keys = ["zero", "one", "three", "new_length", "matched_length", "cold_long"]
labels = ["48 · no warm-up", "48 · one short", "48 · three short", "512 · one short",
          "512 · one long", "512 · no warm-up"]
estimates = [conditions[key]["penalty_ms"] for key in keys]
means = [row["mean"] for row in estimates]
errors = [[mean - row["ci95"][0] for mean, row in zip(means, estimates, strict=True)],
          [row["ci95"][1] - mean for mean, row in zip(means, estimates, strict=True)]]
right.axvspan(-10, 10, color="#e2eee3", label="±10 ms margin")
right.errorbar(means, labels, xerr=errors, fmt="o", color="#285038", capsize=3)
right.invert_yaxis()
right.set(title="Extra wait on the first measured request", xlabel="Mean TTFT penalty (ms)")
right.legend(loc="lower right", frameon=False)
for axis in (left, right):
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=0.2)
fig.tight_layout()
for suffix in ("png", "svg"):
    fig.savefig(HERE / f"cold-start.{suffix}", dpi=180)

svg = HERE / "cold-start.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
