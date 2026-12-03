import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import pandas as pd

    EXPERIMENTS_DIR = Path(__file__).resolve().parents[1] / "experiments"
    # The views below expect the single-request schema written by the
    # baseline_a runner (Runtime Stability); other experiments have their own figures.
    SUPPORTED_BENCHMARKS = {"baseline_a"}
    return EXPERIMENTS_DIR, SUPPORTED_BENCHMARKS, alt, json, mo, pd


@app.cell
def _(EXPERIMENTS_DIR, SUPPORTED_BENCHMARKS, json, mo):
    def _benchmark(exp_dir):
        configs = sorted(exp_dir.glob("runs/*/config.json"))
        return json.loads(configs[-1].read_text()).get("benchmark") if configs else None

    # experiments/<level>/<experiment>/runs/<timestamp>/
    experiments = sorted(
        str(p.relative_to(EXPERIMENTS_DIR))
        for p in EXPERIMENTS_DIR.glob("*/*")
        if _benchmark(p) in SUPPORTED_BENCHMARKS
    )
    experiment_picker = mo.ui.dropdown(
        options=experiments, value=experiments[0] if experiments else None, label="Experiment"
    )
    experiment_picker
    return (experiment_picker,)


@app.cell
def _(EXPERIMENTS_DIR, experiment_picker):
    RUNS_DIR = EXPERIMENTS_DIR / experiment_picker.value / "runs"
    return (RUNS_DIR,)


@app.cell
def _(mo):
    mo.md("""
    # Inference benchmark explorer

    Interactive exploration of raw runs (`experiments/<level>/<experiment>/runs/`).
    Warm-up requests are shown but excluded from the statistics.
    """)


@app.cell
def _(RUNS_DIR, mo):
    runs = sorted(p.name for p in RUNS_DIR.iterdir() if (p / "requests.jsonl").exists())
    run_picker = mo.ui.dropdown(options=runs, value=runs[-1] if runs else None, label="Run")
    run_picker
    return run_picker, runs


@app.cell
def _(RUNS_DIR, json, pd):
    def load_run(name: str):
        d = RUNS_DIR / name
        df = pd.read_json(d / "requests.jsonl", lines=True)
        df["seq"] = range(len(df))  # global order, warm-up first
        df["run"] = name
        env = json.loads((d / "env.json").read_text())
        config = json.loads((d / "config.json").read_text())
        return df, env, config

    def flag_outliers(s: pd.Series, k: float = 3.0) -> pd.Series:
        med = s.median()
        mad = (s - med).abs().median()
        return (s - med).abs() > k * 1.4826 * mad if mad > 0 else pd.Series(False, index=s.index)

    def stats(s: pd.Series) -> dict:
        return {
            "mean": s.mean(),
            "std": s.std(),
            "cv_%": 100 * s.std() / s.mean(),
            "p50": s.quantile(0.50),
            "p90": s.quantile(0.90),
            "p95": s.quantile(0.95),
            "p99": s.quantile(0.99),
            "max": s.max(),
        }

    return flag_outliers, load_run, stats


@app.cell
def _(flag_outliers, load_run, run_picker):
    df, env, config = load_run(run_picker.value)
    measured = df[df["phase"] == "measured"].copy()
    measured["outlier"] = flag_outliers(measured["ttft_ms"])
    df["outlier"] = False
    df.loc[measured.index, "outlier"] = measured["outlier"]
    df["status"] = df["phase"].where(~df["outlier"], "outlier")
    return config, df, env, measured


@app.cell
def _(config, env, measured, mo):
    _acc = measured["correct"].mean()
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{measured['ttft_ms'].median():.1f} ms", label="TTFT p50"),
                    mo.stat(f"{measured['ttft_ms'].quantile(0.99):.1f} ms", label="TTFT p99"),
                    mo.stat(f"{measured['e2e_ms'].median():.1f} ms", label="E2E p50"),
                    mo.stat(
                        f"{100 * measured['ttft_ms'].std() / measured['ttft_ms'].mean():.1f} %",
                        label="TTFT CV",
                    ),
                    mo.stat(f"{100 * _acc:.0f} %", label="Accuracy"),
                    mo.stat(str(int(measured["outlier"].sum())), label="Outliers (3 MAD)"),
                ]
            ),
            mo.accordion(
                {
                    "Environment": mo.ui.table(
                        [{"key": k, "value": str(v)} for k, v in env.items()], selection=None
                    ),
                    "Config": mo.ui.table(
                        [
                            {"key": k, "value": str(v)}
                            for k, v in config.items()
                            if k not in ("messages", "prompt")
                        ],
                        selection=None,
                    ),
                    "Prompt": mo.md(f"```\n{config['prompt']}\n```"),
                }
            ),
        ]
    )


@app.cell
def _(mo):
    mo.md("""
    ## 1. TTFT per request — warm-up effect and stability

    Log scale: the cold first request is ~4× slower than steady state.
    Red points are outliers (> 3 scaled MADs from the median of measured requests).
    """)


@app.cell
def _(alt, df, measured):
    _color = alt.Color(
        "status:N",
        scale=alt.Scale(
            domain=["warmup", "measured", "outlier"], range=["#f59e0b", "#3b82f6", "#ef4444"]
        ),
        title=None,
    )
    _points = (
        alt.Chart(df)
        .mark_circle(size=40)
        .encode(
            x=alt.X("seq:Q", title="Request # (warm-up first)"),
            y=alt.Y("ttft_ms:Q", scale=alt.Scale(type="log"), title="TTFT (ms, log)"),
            color=_color,
            tooltip=["phase", "index", "ttft_ms", "prefill_ms", "e2e_ms", "text"],
        )
    )
    _median = (
        alt.Chart(measured)
        .mark_rule(strokeDash=[4, 4], color="gray")
        .encode(y="median(ttft_ms):Q")
    )
    _rolling = (
        alt.Chart(measured)
        .transform_window(rolling="mean(ttft_ms)", frame=[-5, 4], sort=[{"field": "seq"}])
        .mark_line(color="black", opacity=0.6)
        .encode(x="seq:Q", y="rolling:Q")
    )
    (_points + _median + _rolling).properties(width=750, height=320).interactive()


@app.cell
def _(mo):
    mo.md("""
    ## 2. Distributions (measured only)
    """)


@app.cell
def _(mo):
    metric_picker = mo.ui.dropdown(
        options=["ttft_ms", "e2e_ms", "prefill_ms", "decode_ms", "ttft_overhead_ms"],
        value="ttft_ms",
        label="Metric",
    )
    metric_picker
    return (metric_picker,)


@app.cell
def _(alt, measured, metric_picker):
    _m = metric_picker.value
    _hist = (
        alt.Chart(measured)
        .mark_bar(color="#3b82f6")
        .encode(
            x=alt.X(f"{_m}:Q", bin=alt.Bin(maxbins=40), title=_m),
            y=alt.Y("count():Q", title="Requests"),
        )
    )
    _rules = (
        alt.Chart(measured)
        .transform_quantile(_m, probs=[0.5, 0.95, 0.99], as_=["p", "v"])
        .mark_rule(color="#ef4444", strokeDash=[4, 4])
        .encode(x="v:Q", tooltip=[alt.Tooltip("p:Q", title="quantile"), "v:Q"])
    )
    (_hist + _rules).properties(width=750, height=260)


@app.cell
def _(mo):
    mo.md("""
    ## 3. Where does the time go?

    `prefill` (reported by mlx-lm) + `ttft_overhead` (tokenization, first sampling,
    detokenization) = TTFT; `decode` = E2E − TTFT.
    """)


@app.cell
def _(alt, measured, pd):
    _parts = pd.DataFrame(
        {
            "component": ["prefill", "ttft_overhead", "decode"],
            "ms": [
                measured["prefill_ms"].median(),
                measured["ttft_overhead_ms"].median(),
                measured["decode_ms"].median(),
            ],
        }
    )
    alt.Chart(_parts).mark_bar().encode(
        x=alt.X("sum(ms):Q", title="Median latency (ms)"),
        color=alt.Color("component:N", sort=["prefill", "ttft_overhead", "decode"]),
        order=alt.Order("component:N"),
        tooltip=["component", alt.Tooltip("ms:Q", format=".2f")],
    ).properties(width=750, height=80)


@app.cell
def _(measured, mo, pd, stats):
    _cols = ["ttft_ms", "e2e_ms", "prefill_ms", "ttft_overhead_ms", "decode_ms", "peak_memory_gb"]
    mo.ui.table(
        pd.DataFrame({c: stats(measured[c]) for c in _cols}).T.round(2).reset_index(names="metric"),
        selection=None,
    )


@app.cell
def _(mo):
    mo.md("""
    ## 4. Run-to-run comparison

    Within-run variance is not enough for a reference: compare several runs
    recorded in separate sessions.
    """)


@app.cell
def _(load_run, pd, runs, stats):
    _rows = []
    _all = []
    for _r in runs:
        _df, _env, _ = load_run(_r)
        _m = _df[_df["phase"] == "measured"]
        _all.append(_m)
        _s = stats(_m["ttft_ms"])
        _rows.append(
            {
                "run": _r,
                "n": len(_m),
                "cold_ttft_ms": _df[_df["phase"] == "warmup"]["ttft_ms"].iloc[0]
                if (_df["phase"] == "warmup").any()
                else None,
                "ttft_p50": _s["p50"],
                "ttft_p95": _s["p95"],
                "ttft_p99": _s["p99"],
                "ttft_cv_%": _s["cv_%"],
                "e2e_p50": _m["e2e_ms"].median(),
                "accuracy": _m["correct"].mean(),
                "git": f"{_env.get('git_commit')}{ {True: '*', False: '', None: '?'}[_env.get('git_dirty')] }",
                "power": _env.get("power_source"),
            }
        )
    runs_summary = pd.DataFrame(_rows).round(2)
    all_measured = pd.concat(_all, ignore_index=True)
    runs_summary
    return (all_measured,)


@app.cell
def _(all_measured, alt):
    alt.Chart(all_measured).mark_boxplot(extent="min-max").encode(
        x=alt.X("run:N", title=None),
        y=alt.Y("ttft_ms:Q", title="TTFT (ms)", scale=alt.Scale(zero=False)),
    ).properties(width=750, height=260)


if __name__ == "__main__":
    app.run()
