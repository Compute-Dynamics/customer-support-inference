"""Experiments end to end on a fake backend: run loop, records, summaries, fits."""

import json
from pathlib import Path

import pytest
from fakes import FakeBackend

from customer_support_inference.backends.base import Backend
from customer_support_inference.benchmarks import baseline_a, output_length_scaling as ols
from customer_support_inference.benchmarks.runner import interleaved_cells

ROOT = Path(__file__).resolve().parents[1]


def test_fake_and_mlx_backends_satisfy_the_protocol():
    from customer_support_inference.backends.mlx_backend import MLXBackend

    assert isinstance(FakeBackend(), Backend)
    assert isinstance(MLXBackend("any/model"), Backend)  # structural check, nothing loaded


def test_run_writes_the_standard_run_layout(tmp_path):
    run_dir, rows, summary = baseline_a.run(FakeBackend(), warmup=2, iterations=5, out=tmp_path, verbose=False)
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "config.json", "env.json", "requests.jsonl", "summary.json",
    ]
    lines = [json.loads(x) for x in (run_dir / "requests.jsonl").open()]
    assert lines == rows
    assert [r["phase"] for r in rows] == ["warmup"] * 2 + ["measured"] * 5
    assert json.loads((run_dir / "config.json").read_text())["benchmark"] == "baseline_a"
    env = json.loads((run_dir / "env.json").read_text())
    assert env["model_revision"] == "fake-revision"
    assert "git_dirty" in env and "git_commit" in env


def test_runtime_stability_summary(tmp_path):
    _, _, summary = baseline_a.run(FakeBackend(), warmup=1, iterations=4, out=tmp_path, verbose=False)
    assert summary["accuracy"] == 1.0
    assert summary["stats"]["ttft_ms"]["p50"] == 100.0
    assert summary["stats"]["decode_ms"]["p50"] == 20.0 + 14.0  # one step + tail
    assert summary["stats"]["ttft_overhead_ms"]["p50"] == 1.0
    assert summary["generation_tokens"] == [2]


def test_wrong_output_lowers_accuracy(tmp_path):
    _, _, summary = baseline_a.run(FakeBackend(text="refund"), warmup=0, iterations=3, out=tmp_path, verbose=False)
    assert summary["accuracy"] == 0.0


def test_output_length_scaling_recovers_known_costs(tmp_path):
    backend = FakeBackend()
    _, rows, summary = ols.run(backend, warmup=1, reps=3, levels=[1, 2, 4, 8, 16], out=tmp_path, verbose=False)
    assert summary["all_exact_length"] is True
    assert all(ignore_eos for _, _, ignore_eos in backend.calls)
    pipelined = summary["engines"]["pipelined"]["fit"]
    sync = summary["engines"]["sync"]["fit"]
    assert pipelined["tpot_ms"] == pytest.approx(20.0)
    assert pipelined["fixed_ms"] == pytest.approx(14.0)
    assert sync["tpot_ms"] == pytest.approx(21.0)
    assert sync["fixed_ms"] == pytest.approx(0.0, abs=1e-9)
    per_n = summary["engines"]["pipelined"]["per_level"]
    assert per_n[4]["tpot_ms"]["p50"] == 20.0
    assert per_n[1]["tpot_ms"] is None


def test_record_derives_itl_and_tpot_without_the_last_gap():
    r = FakeBackend()._result(5, True, tpot=20.0, tail=14.0)
    d = ols.record(r, 5)
    assert d["itl_ms"] == [20.0] * 4
    assert d["tpot_ms"] == 20.0
    assert d["exact_length"] is True
    assert "text" not in d


def test_interleaving_is_seeded_and_complete():
    cells = [{"engine": e, "n_target": n} for e in ("a", "b") for n in (1, 2, 4)]
    a, b = interleaved_cells(cells, 3, seed=0), interleaved_cells(cells, 3, seed=0)
    assert a == b
    for rep in range(3):
        rep_cells = [{k: v for k, v in c.items() if k != "rep"} for c in a if c["rep"] == rep]
        assert sorted(map(str, rep_cells)) == sorted(map(str, cells))


def test_plan_reproduces_the_published_run_schedule():
    """The refactored plan must produce exactly the order used for the published run."""
    run_dir = ROOT / "experiments/level-1-characterization/output-length-scaling/runs/20261203-161420"
    published = [json.loads(x) for x in (run_dir / "requests.jsonl").open()]
    config = json.loads((run_dir / "config.json").read_text())
    planned = ols.plan(config["warmup"], config["reps"], config["seed"])
    assert [(p.phase, p.params["rep"], p.params["engine"], p.params["n_target"]) for p in planned] == [
        (r["phase"], r["rep"], r["engine"], r["n_target"]) for r in published
    ]


def test_pipelining_ablation_end_to_end(tmp_path):
    from customer_support_inference.benchmarks import pipelining_ablation as pa

    backend = FakeBackend()
    run_dir, rows, summary = pa.run(backend, warmup=1, reps=2, levels=[1, 8], out=tmp_path, verbose=False)
    n_cells = 3 * 2 + 3  # (2 lengths + eos) x 3 engines
    assert len(rows) == 1 * 2 * 3 + 2 * n_cells
    assert summary["identical_text_across_engines"] is True
    by = {(c["stop"], c["n_target"]): c["engines"] for c in summary["cells"]}
    assert by[("length", 8)]["original"]["tail_ms"]["p50"] == 14.0
    assert by[("length", 8)]["patched"]["tail_ms"]["p50"] == 0.0
    assert by[("eos", None)]["patched"]["tail_ms"]["p50"] == 14.0
    config = json.loads((run_dir / "config.json").read_text())
    assert "+            if max_tokens < 0 or n + 1 < max_tokens:" in config["patch"]
