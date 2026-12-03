"""A deterministic fake backend: runs experiments without a model or a GPU."""

from __future__ import annotations

from customer_support_inference.core.records import RequestResult


class FakeBackend:
    """Synthetic timings with known ground truth.

    generate():         TTFT 100 ms, 20 ms per extra token, 14 ms tail (pipelined-like)
    generate_patched(): like generate(), but no tail when stopping on max_tokens
    generate_sync():    TTFT 100 ms, 21 ms per extra token, no tail (control-like)
    Without ignore_eos, generation stops after `natural_length` tokens.
    """

    name = "fake"

    def __init__(self, model_id: str = "fake/model", text: str = "billing", natural_length: int = 2):
        self.model_id = model_id
        self.load_time_s: float | None = None
        self.text = text
        self.natural_length = natural_length
        self.calls: list[tuple[str, int, bool]] = []

    def load(self) -> float:
        self.load_time_s = 0.0
        return 0.0

    def model_revision(self) -> str | None:
        return "fake-revision"

    def build_prompt(self, messages: list[dict], enable_thinking: bool = False) -> str:
        return "\n".join(m["content"] for m in messages)

    @property
    def eos_token_ids(self) -> list[int]:
        return [0]

    def _result(self, max_tokens, ignore_eos, tpot, tail) -> RequestResult:
        n = max_tokens if ignore_eos else min(max_tokens, self.natural_length)
        times = [100.0 + i * tpot for i in range(n)]
        e2e = times[-1] + tail
        return RequestResult(
            text=self.text, finish_reason="length" if n == max_tokens else "stop",
            prompt_tokens=48, generation_tokens=n, ttft_ms=times[0], e2e_ms=e2e,
            prefill_ms=99.0, decode_ms=e2e - times[0], tail_ms=tail, prompt_tps=480.0,
            generation_tps=1000 / tpot, peak_memory_gb=1.0, token_times_ms=times,
        )

    def generate(self, prompt: str, max_tokens: int, ignore_eos: bool = False) -> RequestResult:
        self.calls.append(("generate", max_tokens, ignore_eos))
        return self._result(max_tokens, ignore_eos, tpot=20.0, tail=14.0)

    def generate_patched(self, prompt: str, max_tokens: int, ignore_eos: bool = False) -> RequestResult:
        self.calls.append(("generate_patched", max_tokens, ignore_eos))
        return self._result(max_tokens, ignore_eos, tpot=20.0, tail=0.0 if ignore_eos else 14.0)

    def generate_sync(self, prompt: str, max_tokens: int, ignore_eos: bool = False) -> RequestResult:
        self.calls.append(("generate_sync", max_tokens, ignore_eos))
        return self._result(max_tokens, ignore_eos, tpot=21.0, tail=0.0)
