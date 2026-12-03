"""Interface every inference backend implements.

Runners and environment capture depend on this Protocol only, so a new
backend (llama.cpp, vLLM, ...) or a fake one in tests can be plugged in
without touching them.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from customer_support_inference.core.records import RequestResult


@runtime_checkable
class Backend(Protocol):
    name: str
    model_id: str
    load_time_s: float | None

    def load(self) -> float:
        """Load the model; return the load time in seconds."""
        ...

    def model_revision(self) -> str | None:
        """Exact revision of the loaded weights, if known."""
        ...

    def build_prompt(self, messages: list[dict], enable_thinking: bool = False) -> str:
        """Apply the model's chat template."""
        ...

    def generate(self, prompt: str, max_tokens: int, ignore_eos: bool = False) -> RequestResult:
        """Run one request.

        ignore_eos: never stop on end-of-sequence, so exactly max_tokens are
        generated (same meaning as vLLM's `ignore_eos`).
        """
        ...
