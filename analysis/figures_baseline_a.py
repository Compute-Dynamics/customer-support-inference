"""Generate publication figures and result tables for Baseline A.

Reference runs = runs recorded from a clean, committed tree (env.git_dirty is
False). Other runs are kept as "exploratory" and shown only in the run-to-run
comparison.

Usage:
    uv run python analysis/figures_baseline_a.py
Outputs:
    experiments/inference-baseline/baseline-a/figures/*.png
    experiments/inference-baseline/baseline-a/figures/results.md
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "inference-baseline" / "baseline-a"
RUNS = EXP / "runs"
OUT = EXP / "figures"

# Reference palette (dataviz skill, light mode); slots 1-3 validate all-pairs.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "svg.fonttype": "none",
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


def save(fig, name: str) -> None:
    """Save as SVG (vector, used in the docs) and PNG (slides, previews)."""
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def mad_outliers(s: pd.Series, k: float = 3.0) -> pd.Series:
    med = s.median()
    mad = (s - med).abs().median()
    return (s - med).abs() > k * 1.4826 * mad if mad > 0 else s * False


def load_runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, meta = [], []
    for d in sorted(p for p in RUNS.iterdir() if (p / "requests.jsonl").exists()):
        df = pd.read_json(d / "requests.jsonl", lines=True)
        env = json.loads((d / "env.json").read_text())
        df["run"] = d.name
        df["seq"] = range(len(df))
        df["reference"] = not env["git_dirty"]
        m = df["phase"] == "measured"
        df["outlier"] = False
        df.loc[m, "outlier"] = mad_outliers(df.loc[m, "ttft_ms"])
        frames.append(df)
        meta.append({"run": d.name, "reference": not env["git_dirty"], **env})
    return pd.concat(frames, ignore_index=True), pd.DataFrame(meta)


def fig_timeline(df: pd.DataFrame, refs: list[str]) -> None:
    fig, axes = plt.subplots(len(refs), 1, figsize=(9, 2.2 * len(refs)), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    meas = df[(df["run"].isin(refs)) & (df["phase"] == "measured")]["ttft_ms"]
    bottom, top = meas.min() - 4, meas.max() + 8  # common scale so panels compare
    for ax, run in zip(axes, refs):
        r = df[df["run"] == run]
        w, m = r[r["phase"] == "warmup"], r[r["phase"] == "measured"]
        ax.set_ylim(bottom, top)
        ax.plot(m["seq"], m["ttft_ms"], color=BLUE, lw=1.2, label="Measured")
        ax.scatter(w["seq"], w["ttft_ms"].clip(upper=top - 1.5), s=36, color=ORANGE, zorder=3,
                   label="Warm-up", clip_on=False)
        cold = w["ttft_ms"].iloc[0]
        if cold > top:
            ax.annotate(f"cold {cold:.0f} ms (off scale)", (w["seq"].iloc[0], top - 1.5),
                        xytext=(8, -4), textcoords="offset points", fontsize=8, color=TEXT, va="top")
        o = m[m["outlier"]]
        ax.scatter(o["seq"], o["ttft_ms"], s=60, facecolors="none", edgecolors=TEXT, lw=1,
                   zorder=4, label="Outlier (> 3 MAD)")
        med = m["ttft_ms"].median()
        ax.axhline(med, color=GRAY, lw=1, ls="--")
        ax.text(r["seq"].max() + 1, med, f"p50 {med:.0f} ms", va="center", fontsize=8, color=TEXT2)
        ax.set_title(run, fontsize=8, color=TEXT2, fontweight="normal", loc="right")
        ax.set_ylabel("TTFT (ms)")
    fig.suptitle("TTFT per request: one cold request, then a stable plateau",
                 x=0.06, ha="left", fontweight="bold", fontsize=11, color=TEXT)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 1.32), ncol=3, fontsize=8)
    fig.tight_layout()
    axes[-1].set_xlabel("Request # (3 warm-up + 100 measured)")
    save(fig, "01_ttft_timeline")


def fig_warmup(df: pd.DataFrame, refs: list[str]) -> None:
    rows = []
    for run in refs:
        r = df[df["run"] == run]
        rows.append((run, r[r["phase"] == "warmup"]["ttft_ms"].iloc[0],
                     r[r["phase"] == "measured"]["ttft_ms"].median()))
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    cold = [c for _, c, _ in rows]
    warm = [w for _, _, w in rows]
    b1 = ax.bar(x - 0.18, cold, 0.34, color=ORANGE, label="First request (cold)")
    b2 = ax.bar(x + 0.18, warm, 0.34, color=BLUE, label="Steady state (p50)")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.0f", fontsize=8, color=TEXT, padding=2)
    ax.set_xticks(x, [r for r, _, _ in rows], fontsize=8)
    ax.set_ylabel("TTFT (ms)")
    ax.set_title(f"Warm-up effect: cold start is {np.mean(cold) / np.mean(warm):.1f}x slower")
    ax.set_ylim(0, max(cold) * 1.3)
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    ax.grid(axis="x", visible=False)
    save(fig, "02_warmup_effect")


def fig_distribution(df: pd.DataFrame, refs: list[str]) -> None:
    m = df[(df["run"].isin(refs)) & (df["phase"] == "measured")]["ttft_ms"]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.hist(m, bins=50, color=BLUE, edgecolor="white", linewidth=0.5)
    for q, label in ((0.5, "p50"), (0.95, "p95"), (0.99, "p99")):
        v = m.quantile(q)
        ax.axvline(v, color=TEXT2, lw=1, ls="--")
        ax.text(v, ax.get_ylim()[1] * 0.95, f" {label} {v:.1f}", fontsize=8, color=TEXT, va="top")
    ax.set_xlabel("TTFT (ms)")
    ax.set_ylabel("Requests")
    ax.set_title(f"TTFT distribution, {len(refs)} reference runs pooled (n={len(m)})")
    ax.grid(axis="x", visible=False)
    save(fig, "03_ttft_distribution")


def fig_breakdown(df: pd.DataFrame, refs: list[str]) -> None:
    m = df[(df["run"].isin(refs)) & (df["phase"] == "measured")]
    parts = [
        ("Prefill", m["prefill_ms"].median(), BLUE),
        ("Overhead", m["ttft_overhead_ms"].median(), ORANGE),
        ("Decode (1 step + EOS)", m["decode_ms"].median(), AQUA),
    ]
    fig, ax = plt.subplots(figsize=(9, 2.2))
    left = 0.0
    for i, (name, v, c) in enumerate(parts):
        ax.barh(0, v, left=left, color=c, height=0.5, edgecolor="white", linewidth=2)
        y = 0.34 if i != 1 else -0.34
        ax.annotate(f"{name}  {v:.1f} ms", (left + v / 2, 0.25 if y > 0 else -0.25),
                    xytext=(left + v / 2, y), ha="center", va="bottom" if y > 0 else "top",
                    fontsize=8, color=TEXT,
                    arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.8} if v < 8 else None)
        left += v
    ax.text(left + 2, 0, f"E2E {left:.0f} ms", va="center", fontsize=9, color=TEXT, fontweight="bold")
    ax.set_xlim(0, left * 1.15)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    ax.set_xlabel("Median latency (ms), 3 reference runs pooled")
    ax.set_title("Where the time goes: TTFT is almost entirely prefill")
    ax.grid(axis="y", visible=False)
    save(fig, "04_latency_breakdown")


def fig_runs(df: pd.DataFrame, meta: pd.DataFrame) -> None:
    m = df[df["phase"] == "measured"]
    runs = list(meta["run"])
    data = [m[m["run"] == r]["ttft_ms"].values for r in runs]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bp = ax.boxplot(data, whis=(0, 100), widths=0.5, patch_artist=True,
                    medianprops={"color": TEXT, "lw": 1.5})
    for patch, ref in zip(bp["boxes"], meta["reference"]):
        patch.set_facecolor(BLUE if ref else "white")
        patch.set_edgecolor(BLUE if ref else GRAY)
        patch.set_hatch("" if ref else "///")
    labels = [f"{r}\n{'reference' if ref else 'exploratory'}" for r, ref in zip(runs, meta["reference"])]
    ax.set_xticks(range(1, len(runs) + 1), labels, fontsize=8)
    ax.set_ylabel("TTFT (ms)")
    ax.set_title("Run-to-run comparison (box = IQR, whiskers = min-max)")
    ax.grid(axis="x", visible=False)
    save(fig, "05_run_comparison")


def results_table(df: pd.DataFrame, meta: pd.DataFrame, refs: list[str]) -> str:
    lines = [
        "| Run | Type | Cold TTFT | TTFT p50 | p95 | p99 | max | CV | E2E p50 | Decode p50 | Outliers | Accuracy |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, row in meta.iterrows():
        r = df[df["run"] == row["run"]]
        m = r[r["phase"] == "measured"]
        t = m["ttft_ms"]
        lines.append(
            f"| `{row['run']}` | {'reference' if row['reference'] else 'exploratory'} "
            f"| {r[r['phase'] == 'warmup']['ttft_ms'].iloc[0]:.0f} | {t.median():.1f} "
            f"| {t.quantile(.95):.1f} | {t.quantile(.99):.1f} | {t.max():.1f} "
            f"| {100 * t.std() / t.mean():.1f} % | {m['e2e_ms'].median():.1f} "
            f"| {m['decode_ms'].median():.1f} | {int(m['outlier'].sum())} | {100 * m['correct'].mean():.0f} % |"
        )
    p50s = np.array([df[(df["run"] == r) & (df["phase"] == "measured")]["ttft_ms"].median() for r in refs])
    lines += [
        "",
        f"Reference TTFT p50 across runs (n={len(refs)}): **{p50s.mean():.1f} ms ± {p50s.std(ddof=1):.1f} ms** "
        f"(CV {100 * p50s.std(ddof=1) / p50s.mean():.1f} %). All values in ms.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df, meta = load_runs()
    refs = list(meta[meta["reference"]]["run"])
    fig_timeline(df, refs)
    fig_warmup(df, refs)
    fig_distribution(df, refs)
    fig_breakdown(df, refs)
    fig_runs(df, meta)
    (OUT / "results.md").write_text(results_table(df, meta, refs))
    print(f"Wrote figures and results.md to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
