"""MLX inference backend instrumented for benchmarking.

Timing definitions (all wall-clock, `time.perf_counter_ns`, host side):
- ttft:    from the call to `generate()` to the first token yielded by
           `stream_generate` (includes tokenization, prefill, first sampling
           step and detokenization of that token).
- prefill: prompt processing time as reported by mlx-lm
           (`prompt_tokens / prompt_tps`), measured inside `stream_generate`.
- e2e:     from the call to `generate()` until `stream_generate` returns. This
           includes the stream synchronization done when mlx-lm leaves its
           `wired_limit` context, after the last response is yielded.
- tail:    e2e minus the time of the last yielded response.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load, stream_generate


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
    tail_ms: float  # e2e - last yielded response
    prompt_tps: float
    generation_tps: float  # as reported by mlx-lm (noisy for very short outputs)
    peak_memory_gb: float
    token_times_ms: list[float] = field(default_factory=list)  # relative to start
    wall_start_unix: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class MLXBackend:
    name = "mlx"

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.model = None
        self.tokenizer = None
        self.load_time_s: float | None = None
        self.model_path: Path | None = None

    def load(self) -> float:
        t0 = time.perf_counter()
        self.model, self.tokenizer = load(self.model_id)
        mx.eval(self.model.parameters())
        self.load_time_s = time.perf_counter() - t0
        return self.load_time_s

    def model_revision(self) -> str | None:
        """Hugging Face snapshot hash of the loaded weights, if cached locally."""
        try:
            from huggingface_hub.constants import HF_HUB_CACHE

            repo_dir = Path(HF_HUB_CACHE) / ("models--" + self.model_id.replace("/", "--"))
            return (repo_dir / "refs" / "main").read_text().strip()
        except Exception:
            return None

    def build_prompt(self, messages: list[dict], enable_thinking: bool = False) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    def generate_sync(
        self, prompt: str, max_tokens: int, logits_processors: list | None = None
    ) -> RequestResult:
        """Reference greedy loop WITHOUT mlx-lm's one-step-ahead pipelining.

        Each decode step is evaluated before the next one is built, so no
        speculative step is left in flight when generation stops. Used as a
        control to attribute the end-of-generation cost of `generate()`.
        Same wired-limit context as `stream_generate`.
        """
        from mlx_lm.generate import wired_limit
        from mlx_lm.models.cache import make_prompt_cache

        if self.model is None:
            raise RuntimeError("Call load() before generate_sync().")

        mx.reset_peak_memory()
        wall_start = time.time()
        start = time.perf_counter_ns()
        token_times_ms: list[float] = []
        processors = logits_processors or []

        with wired_limit(self.model, [mx.default_stream(mx.default_device())]):
            ids = mx.array(self.tokenizer.encode(prompt, add_special_tokens=False))
            detok = self.tokenizer.detokenizer
            detok.reset()
            cache = make_prompt_cache(self.model)
            logits = self.model(ids[None], cache=cache)[:, -1, :]
            mx.eval(logits)
            prefill_ms = (time.perf_counter_ns() - start) / 1e6
            history = ids
            for i in range(max_tokens):
                for proc in processors:
                    logits = proc(history, logits)
                tok = mx.argmax(logits, axis=-1)
                mx.eval(tok)
                detok.add_token(tok.item())
                token_times_ms.append((time.perf_counter_ns() - start) / 1e6)
                if i == max_tokens - 1:
                    break
                history = mx.concatenate([history, tok])
                logits = self.model(tok[None], cache=cache)[:, -1, :]
            detok.finalize()

        e2e_ms = (time.perf_counter_ns() - start) / 1e6
        ttft_ms = token_times_ms[0]
        gaps = np.diff(token_times_ms)
        return RequestResult(
            text=detok.text.strip(),
            finish_reason="length",
            prompt_tokens=int(ids.size),
            generation_tokens=len(token_times_ms),
            ttft_ms=ttft_ms,
            e2e_ms=e2e_ms,
            prefill_ms=prefill_ms,
            decode_ms=e2e_ms - ttft_ms,
            tail_ms=e2e_ms - token_times_ms[-1],
            prompt_tps=ids.size / prefill_ms * 1000,
            generation_tps=(len(gaps) / gaps.sum() * 1000) if len(gaps) else 0.0,
            peak_memory_gb=mx.get_peak_memory() / 1e9,
            token_times_ms=token_times_ms,
            wall_start_unix=wall_start,
        )

    def generate(self, prompt: str, max_tokens: int, **gen_kwargs) -> RequestResult:
        """Run one request. `gen_kwargs` go to `stream_generate` (e.g. logits_processors)."""
        if self.model is None:
            raise RuntimeError("Call load() before generate().")

        mx.reset_peak_memory()
        wall_start = time.time()
        start = time.perf_counter_ns()
        token_times_ms: list[float] = []
        text = ""
        last = None

        for response in stream_generate(
            self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens, **gen_kwargs
        ):
            token_times_ms.append((time.perf_counter_ns() - start) / 1e6)
            text += response.text
            last = response

        e2e_ms = (time.perf_counter_ns() - start) / 1e6
        assert last is not None, "stream_generate yielded nothing"

        ttft_ms = token_times_ms[0]
        return RequestResult(
            text=text.strip(),
            finish_reason=last.finish_reason,
            prompt_tokens=last.prompt_tokens,
            generation_tokens=last.generation_tokens,
            ttft_ms=ttft_ms,
            e2e_ms=e2e_ms,
            prefill_ms=last.prompt_tokens / last.prompt_tps * 1000,
            decode_ms=e2e_ms - ttft_ms,
            tail_ms=e2e_ms - token_times_ms[-1],
            prompt_tps=last.prompt_tps,
            generation_tps=last.generation_tps,
            peak_memory_gb=mx.get_peak_memory() / 1e9,
            token_times_ms=token_times_ms,
            wall_start_unix=wall_start,
        )
