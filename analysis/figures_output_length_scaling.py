"""Generate figures and result tables for Output Length Scaling.

Figures use the primary run (PRIMARY_RUN). Every other reference run (clean,
committed tree) is reported as a replication in results.md.

Usage:
    uv run python analysis/figures_output_length_scaling.py
Outputs:
    experiments/level-1-characterization/output-length-scaling/figures/*.{svg,png}
    experiments/level-1-characterization/output-length-scaling/figures/results.md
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
EXP = ROOT / "experiments" / "level-1-characterization" / "output-length-scaling"
RUNS = EXP / "runs"
OUT = EXP / "figures"
ENGINE_COLOR = {"pipelined": BLUE, "sync": ORANGE}
ENGINE_LABEL = {"pipelined": "mlx-lm (pipelined)", "sync": "Sync control (no pipelining)"}
PRIMARY_RUN = "20261203-161420"  # lowest variance; see report "Replication"
BASELINE_A_DECODE_MS = 33.4  # median decode of the Runtime Stability reference runs


def save(fig, name: str) -> None:
    _save(fig, OUT, name)


def reference_runs() -> list[Path]:
    return [
        d for d in sorted(RUNS.iterdir())
        if (d / "summary.json").exists() and json.loads((d / "env.json").read_text()).get("git_dirty") is False
    ]


def replication_md(runs: list[Path]) -> str:
    """Median per-N decode and TPOT for every reference run, side by side."""
    frames = {}
    for d in runs:
        df = pd.read_json(d / "requests.jsonl", lines=True)
        frames[d.name] = df[df["phase"] == "measured"]
    env = {d.name: json.loads((d / "env.json").read_text()) for d in runs}
    out = ["## Replication", "", "| Run | Power | Engine | Median TPOT | Tail | Decode CV at N = 512 | Fit TPOT | Fit fixed |",
           "|---|---|---|---|---|---|---|---|"]
    for name, df in frames.items():
        summ = json.loads((RUNS / name / "summary.json").read_text())
        power = "AC" if "AC" in env[name]["power_source"] else "battery"
        for e in ENGINE_COLOR:
            d = df[df["engine"] == e]
            big = d[d["n_target"] == d["n_target"].max()]["decode_ms"]
            f = summ["engines"][e]["fit"]
            out.append(
                f"| `{name}` | {power} | {ENGINE_LABEL[e]} | {d[d['n_target'] >= 4]['tpot_ms'].median():.2f} "
                f"| {d['tail_ms'].median():.2f} | {100 * big.std() / big.mean():.1f} % "
                f"| {f['tpot_ms']:.2f} | {f['fixed_ms']:.1f} |"
            )
    return "\n".join(out) + "\n"


def fig_decode_vs_n(df: pd.DataFrame, summary: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = np.array(sorted(df["n_target"].unique()))
    for engine, color in ENGINE_COLOR.items():
        d = df[df["engine"] == engine]
        med = d.groupby("n_target")["decode_ms"].median()
        ax.scatter(d["n_target"], d["decode_ms"], s=10, color=color, alpha=0.25, lw=0)
        f = summary["engines"][engine]["fit"]
        label = f"{ENGINE_LABEL[engine]}: {f['fixed_ms']:.1f} ms + (N−1) × {f['tpot_ms']:.2f} ms"
        ax.scatter(med.index, med.values, s=40, color=color, zorder=3, label=label)
        ax.plot(xs, f["fixed_ms"] + (xs - 1) * f["tpot_ms"], color=color, lw=1.2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.set_xlabel("Generated tokens N")
    ax.set_ylabel("Decode time = E2E − TTFT (ms)")
    ax.set_title("Decode time is linear in N; only the pipelined engine has a fixed cost")
    ax.legend(loc="upper left", fontsize=8, title="Median per N, weighted LS fit", title_fontsize=8)
    save(fig, "01_decode_vs_n")


def fig_tail(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    levels = sorted(df["n_target"].unique())
    x = np.arange(len(levels))
    for i, (engine, color) in enumerate(ENGINE_COLOR.items()):
        d = df[df["engine"] == engine]
        med = d.groupby("n_target")["tail_ms"].median().reindex(levels)
        bars = ax.bar(x + (i - 0.5) * 0.38, med.values, 0.36, color=color, label=ENGINE_LABEL[engine])
        ax.bar_label(bars, fmt="%.1f", fontsize=7, color=TEXT, padding=2)
    ax.set_xticks(x, [str(n) for n in levels])
    ax.set_xlabel("Generated tokens N")
    ax.set_ylabel("Tail = E2E − last token (ms)")
    ax.set_title("A fixed end-of-generation cost exists only with pipelining")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, df["tail_ms"].quantile(0.99) * 1.35)
    save(fig, "02_tail_by_engine")


def fig_tpot_vs_n(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    d0 = df[df["n_target"] >= 4]
    gap = d0[d0["engine"] == "sync"]["tpot_ms"].median() - d0[d0["engine"] == "pipelined"]["tpot_ms"].median()
    levels = sorted(d0["n_target"].unique())
    for engine, color in ENGINE_COLOR.items():
        d = d0[d0["engine"] == engine]
        g = d.groupby("n_target")["tpot_ms"]
        med, lo, hi = g.median(), g.quantile(0.1), g.quantile(0.9)
        ax.fill_between(med.index, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(med.index, med.values, color=color, lw=2, marker="o", ms=4, label=ENGINE_LABEL[engine])
    ax.set_xscale("log", base=2)
    ax.set_xticks(levels, [str(x) for x in levels])
    ax.set_xlabel("Generated tokens N")
    ax.set_ylabel("TPOT, median ITL (ms)")
    ax.set_title(f"Per-token cost barely grows with N; pipelining saves {gap:.1f} ms per token")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    ax.text(0.99, 0.02, "Band: p10–p90 over repetitions", transform=ax.transAxes,
            ha="right", fontsize=7, color=TEXT2)
    save(fig, "03_tpot_vs_n")


def fig_explain_33ms(df: pd.DataFrame) -> None:
    p = df[(df["engine"] == "pipelined")]
    tpot = p[p["n_target"] >= 4]["tpot_ms"].median()
    tail = p["tail_ms"].median()
    n2 = p[p["n_target"] == 2]["decode_ms"].median()
    rows = [
        ("Runtime Stability\n(measured)", [(BASELINE_A_DECODE_MS, GRAY, "")]),
        ("This experiment, N = 2\n(measured)", [(n2, GRAY, "")]),
        ("Model:\n1 decode step + tail", [(tpot, BLUE, "1 decode step"), (tail, ORANGE, "Tail (wasted step + sync)")]),
    ]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for i, (label, parts) in enumerate(rows):
        left = 0.0
        for v, c, name in parts:
            ax.barh(i, v, left=left, color=c, height=0.55, edgecolor="white", linewidth=2)
            if name:
                ax.text(left + v / 2, i, f"{name}\n{v:.1f} ms", ha="center", va="center",
                        fontsize=7.5, color="white", fontweight="bold")
            left += v
        ax.text(left + 0.6, i, f"{left:.1f} ms", va="center", fontsize=9, color=TEXT, fontweight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(BASELINE_A_DECODE_MS, n2, tpot + tail) * 1.2)
    ax.set_xlabel("Time after the first token (ms)")
    ax.set_title("Runtime Stability's 33 ms = one decode step + a fixed end-of-generation cost")
    ax.grid(axis="y", visible=False)
    save(fig, "04_explaining_33ms")


def fig_itl_trace(df: pd.DataFrame) -> None:
    nmax = df["n_target"].max()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for engine, color in ENGINE_COLOR.items():
        d = df[(df["engine"] == engine) & (df["n_target"] == nmax)]
        itl = np.array(d["itl_ms"].tolist())
        med = np.median(itl, axis=0)
        ax.plot(np.arange(2, nmax + 1), med, color=color, lw=1, label=ENGINE_LABEL[engine])
    prompt_len = int(df["prompt_tokens"].iloc[0])
    for boundary in range(256, prompt_len + nmax + 1, 256):
        pos = boundary - prompt_len
        ax.axvline(pos, color=GRAY, lw=0.8, ls="--")
        ax.text(pos + 4, ax.get_ylim()[1], f"context = {boundary}\n(KV cache grows)",
                fontsize=7, color=TEXT2, va="top")
    ax.set_xlabel(f"Token position in the output (N = {nmax}, prompt = {prompt_len} tokens)")
    ax.set_ylabel("ITL, median over repetitions (ms)")
    ax.set_title("ITL spikes each time the KV cache is reallocated (every 256 tokens)")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "05_itl_trace")


def results_md(df: pd.DataFrame, summary: dict, run: str) -> str:
    out = [f"Run `{run}`. Values in ms (medians over repetitions).", ""]
    out += ["| Engine | Fixed cost (95 % CI) | TPOT (95 % CI) | R² |", "|---|---|---|---|"]
    for e, es in summary["engines"].items():
        f = es["fit"]
        out.append(
            f"| {ENGINE_LABEL[e]} | {f['fixed_ms']:.1f} [{f['fixed_ci95'][0]:.1f}, {f['fixed_ci95'][1]:.1f}] "
            f"| {f['tpot_ms']:.2f} [{f['tpot_ci95'][0]:.2f}, {f['tpot_ci95'][1]:.2f}] | {f['r2']:.5f} |"
        )
    out += ["", "| N | Decode (pipelined) | Decode (sync) | Tail (pipelined) | Tail (sync) | TPOT (pipelined) | TPOT (sync) |",
            "|---|---|---|---|---|---|---|"]
    for n in sorted(df["n_target"].unique()):
        c = {}
        for e in ENGINE_COLOR:
            d = df[(df["engine"] == e) & (df["n_target"] == n)]
            c[e] = (d["decode_ms"].median(), d["tail_ms"].median(), d["tpot_ms"].median())
        tp = lambda v: "–" if pd.isna(v) else f"{v:.2f}"  # noqa: E731
        out.append(
            f"| {n} | {c['pipelined'][0]:.1f} | {c['sync'][0]:.1f} | {c['pipelined'][1]:.1f} "
            f"| {c['sync'][1]:.1f} | {tp(c['pipelined'][2])} | {tp(c['sync'][2])} |"
        )
    return "\n".join(out) + "\n"


def main() -> None:
    runs = reference_runs()
    run = RUNS / PRIMARY_RUN
    df = pd.read_json(run / "requests.jsonl", lines=True)
    df = df[df["phase"] == "measured"]
    summary = json.loads((run / "summary.json").read_text())
    fig_decode_vs_n(df, summary)
    fig_tail(df)
    fig_tpot_vs_n(df)
    fig_explain_33ms(df)
    fig_itl_trace(df)
    (OUT / "results.md").write_text(results_md(df, summary, run.name) + "\n" + replication_md(runs))
    print(f"Wrote figures and results.md for run {run.name} to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
