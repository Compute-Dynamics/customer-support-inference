import json

import pytest

from customer_support_inference.benchmarks.concurrency_scaling import read_stream, summarize


def sse(event):
    return b"data: " + json.dumps(event).encode() + b"\n"


def test_stream_joins_chunks_and_ignores_progress_comments():
    rows = [
        b": keepalive 4/5\n",
        sse({"choices": [{"delta": {"role": "assistant"}}]}),
        sse({"id": "request-1", "choices": [{"delta": {"content": "DELI"}}]}),
        sse({"choices": [{"delta": {"content": "VERY"}, "finish_reason": "stop"}]}),
        sse({"usage": {"prompt_tokens": 15, "completion_tokens": 3,
                       "prompt_tokens_details": {"cached_tokens": 0}}}),
        b"data: [DONE]\n",
    ]
    result = read_stream(rows, ("DELIVERY",))
    assert result["prediction"] == "DELIVERY"
    assert result["first_content_ns"] <= result["decision_ns"]
    assert result["prompt_tokens"] == 15
    assert result["cached_tokens"] == 0


def test_stream_requires_terminal_event_and_done():
    with pytest.raises(ValueError, match="Incomplete"):
        read_stream([sse({"choices": [{"delta": {"content": "DELIVERY"}}]})], ("DELIVERY",))


def test_burst_throughput_excludes_time_between_waves():
    rows = [{
        "wave": wave, "start_ns": start, "end_ns": start + 1_000_000_000,
        "wave_release_ns": start, "first_content_ns": start + 1, "decision_ns": start + 2,
        "sent_ns": start, "error": None, "prediction": "DELIVERY", "gold": "DELIVERY",
        "output_tokens": 2,
    } for wave, start in enumerate((0, 10_000_000_000))]
    summary = summarize(rows, "burst")
    assert summary["window_s"] == 2
    assert summary["correct_per_s"] == 1
    assert summary["output_tokens_per_s"] == 2
