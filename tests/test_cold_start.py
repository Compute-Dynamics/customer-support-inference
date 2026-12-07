import json
import subprocess
from argparse import Namespace

import pytest

from customer_support_inference.benchmarks import cold_start


def test_startup_intervals_reconstruct_launch_to_first_token():
    events = [
        {"name": name, "ns": ns}
        for name, ns in zip(
            ("entry", "load_begin", "load_end", "generate_begin", "first_token"),
            (110, 150, 210, 230, 300),
            strict=True,
        )
    ]
    events[-1]["request"] = 1
    events.append({"name": "first_token", "ns": 500, "request": 2})
    result = cold_start.intervals(100, 550, events)
    assert result["launch_to_first_token_ms"] == pytest.approx(200 / 1e6)
    assert sum(result["segments_ms"].values()) == pytest.approx(200 / 1e6)
    with pytest.raises(ValueError, match="cross-process clock"):
        cold_start.intervals(115, 550, events)


def test_failed_child_is_not_a_complete_run(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(cold_start.subprocess, "run", fail)
    snapshot = tmp_path / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    with pytest.raises(subprocess.CalledProcessError):
        cold_start.run_child(
            tmp_path, "run", "model", snapshot, {}, [], "short",
            Namespace(trace=None, intervention="none"),
        )
    result = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert result["status"] == "failed"
    assert (tmp_path / "run" / "config.json").is_file()
