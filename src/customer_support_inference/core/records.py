"""Backend-agnostic record of one inference request.

Every backend returns a `RequestResult`; runners serialize it as one line of
requests.jsonl. Field names are part of the run format.

Timing definitions (wall-clock, host side, ms since the call started):
- ttft:    until the first generated token is available to the caller.
- prefill: prompt processing time, as reported or measured by the backend.
- e2e:     until the generate call returns.
- decode:  e2e - ttft.
- tail:    e2e - time of the last generated token (end-of-generation cost).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class RequestResult:
    text: str
    finish_reason: str | None
    prompt_tokens: int
    generation_tokens: int
    ttft_ms: float
    e2e_ms: float
    prefill_ms: float
    decode_ms: float  # e2e - ttft
    tail_ms: float  # e2e - last generated token
    prompt_tps: float
    generation_tps: float  # as reported by the backend (noisy for very short outputs)
    peak_memory_gb: float
    token_times_ms: list[float] = field(default_factory=list)  # relative to call start
    wall_start_unix: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)
