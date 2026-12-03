"""Generate figures and result tables for Pipelining Ablation.

Uses the most recent run recorded from a clean, committed tree.

Usage:
    uv run python analysis/figures_pipelining_ablation.py
Outputs:
    experiments/level-1-characterization/pipelining-ablation/figures/*.{svg,png}
    experiments/level-1-characterization/pipelining-ablation/figures/results.md
"""

from __future__ import annotations

import json
from pathlib import Path

from plot_style import BLUE, GRAY, ORANGE, TEXT, TEXT2  # sets the Agg backend first
from plot_style import save as _save

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "level-1-characterization" / "pipelining-ablation"
RUNS = EXP / "runs"
OUT = EXP / "figures"
ENGINES = ["original", "patched", "sync"]
COLOR = {"original": BLUE, "patched": ORANGE, "sync": GRAY}
LABEL = {"original": "mlx-lm (original)", "patched": "mlx-lm, one line patched", "sync": "Sync control"}


def save(fig, name: str) -> None:
    _save(fig, OUT, name)


def latest_reference_run() -> Path:
    runs = [
        d for d in sorted(RUNS.iterdir())
        if (d / "summary.json").exists() and json.loads((d / "env.json").read_text()).get("git_dirty") is False
    ]
    if not runs:
        raise SystemExit("No reference run (clean tree) found.")
    return runs[-1]


def cell_label(stop: str, n) -> str:
    return "EOS stop\n(classification)" if stop == "eos" else f"N = {int(n)}"


def ordered_cells(df: pd.DataFrame) -> list[tuple[str, float]]:
    lengths = sorted(df[df["stop"] == "length"]["n_target"].dropna().unique())
    eos = [("eos", None)] if (df["stop"] == "eos").any() else []
    return [("length", n) for n in lengths] + eos


def select(df, stop, n, engine=None):
    d = df[df["stop"] == stop]
    d = d[d["n_target"].isna()] if n is None else d[d["n_target"] == n]
    return d if engine is None else d[d["engine"] == engine]


def grouped_bars(ax, df, metric: str, fmt: str = "%.1f") -> None:
    cells = ordered_cells(df)
    x = np.arange(len(cells))
    for i, e in enumerate(ENGINES):
        vals = [select(df, s, n, e)[metric].median() for s, n in cells]
        bars = ax.bar(x + (i - 1) * 0.27, vals, 0.25, color=COLOR[e], label=LABEL[e])
        ax.bar_label(bars, fmt=fmt, fontsize=7, color=TEXT, padding=2)
    ax.set_xticks(x, [cell_label(s, n) for s, n in cells], fontsize=8)
    ax.grid(axis="x", visible=False)
    if cells[-1][0] == "eos" and len(cells) > 1:  # separate EOS stop from length stops
        ax.axvline(len(cells) - 1.5, color=TEXT2, lw=0.8, ls=":")


def fig_tail(df):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    grouped_bars(ax, df, "tail_ms")
    ax.set_ylabel("Tail = E2E − last token (ms), median")
    ax.set_title("One changed line removes the 14 ms tail on max_tokens stops, not on EOS stops")
    ax.set_ylim(0, df["tail_ms"].quantile(0.99) * 1.3)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "01_tail_by_engine")


def fig_tpot(df):
    d = df[df["tpot_ms"].notna()]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    grouped_bars(ax, d, "tpot_ms", fmt="%.2f")
    lo = d.groupby("engine")["tpot_ms"].median().min()
    ax.set_ylim(lo - 1.5, d["tpot_ms"].quantile(0.95) + 0.8)
    ax.set_ylabel("TPOT, median (ms)")
    ax.set_title("The patch keeps the per-token gain of pipelining")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "02_tpot_by_engine")


def fig_ttft(df):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    grouped_bars(ax, df, "ttft_ms")
    lo = df.groupby("engine")["ttft_ms"].median().min()
    ax.set_ylim(lo - 25, df["ttft_ms"].quantile(0.95) + 12)
    ax.set_ylabel("TTFT, median (ms)")
    ax.set_title("TTFT: the patch does not close the gap with the sync control")
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    save(fig, "03_ttft_by_engine")


def results_md(df, summary, run) -> str:
    out = [f"Run `{run}`. Medians in ms over repetitions; [p5, p95] in brackets.", ""]
    out += ["| Stop | N | Engine | Tail | Decode | TTFT | TPOT | Tokens | Identical text |",
            "|---|---|---|---|---|---|---|---|---|"]
    same = {(c["stop"], c["n_target"]): c["identical_text"] for c in summary["cells"]}
    for s, n in ordered_cells(df):
        for e in ENGINES:
            d = select(df, s, n, e)

            def q(col):
                v = d[col].dropna()
                if v.empty:
                    return "–"
                p5, p50, p95 = np.percentile(v, [5, 50, 95])
                return f"{p50:.2f} [{p5:.2f}, {p95:.2f}]" if col == "tpot_ms" else f"{p50:.1f} [{p5:.1f}, {p95:.1f}]"

            toks = ",".join(str(int(t)) for t in sorted(d["generation_tokens"].unique()))
            key = (s, None if n is None else int(n))
            out.append(
                f"| {s} | {'–' if n is None else int(n)} | {LABEL[e]} | {q('tail_ms')} | {q('decode_ms')} "
                f"| {q('ttft_ms')} | {q('tpot_ms')} | {toks} | {'yes' if same.get(key) else 'NO'} |"
            )
    return "\n".join(out) + "\n"


def main() -> None:
    run = latest_reference_run()
    df = pd.read_json(run / "requests.jsonl", lines=True)
    df = df[df["phase"] == "measured"]
    summary = json.loads((run / "summary.json").read_text())
    fig_tail(df)
    fig_tpot(df)
    fig_ttft(df)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.md").write_text(results_md(df, summary, run.name))
    print(f"Wrote figures and results.md for run {run.name} to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
