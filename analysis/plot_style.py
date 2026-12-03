"""Shared figure style for all experiment reports.

Palette: reference palette of the dataviz method (light mode). Slots 1-3
(blue, orange, aqua) validate on all pairs for colour-vision deficiencies.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "customer-support-inference",  # stable element ids across runs
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "legend.frameon": False,
    }
)


def save(fig, out: Path, name: str) -> None:
    """Save as SVG (vector, used in the docs) and PNG (slides, previews)."""
    out.mkdir(parents=True, exist_ok=True)
    # No date metadata, so regenerating unchanged figures produces identical files.
    fig.savefig(out / f"{name}.svg", metadata={"Date": None})
    fig.savefig(out / f"{name}.png", metadata={"Software": None})
    plt.close(fig)
