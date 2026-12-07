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
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load, stream_generate

from customer_support_inference.core.records import RequestResult

__all__ = ["MLXBackend", "RequestResult", "ban_tokens"]


def ban_tokens(token_ids: list[int]):
    """Logits processor that makes the given tokens impossible to sample."""
    ids = mx.array(sorted(token_ids))

    def processor(tokens: mx.array, logits: mx.array) -> mx.array:
        logits[:, ids] = -float("inf")
        return logits

    return processor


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

    @property
    def eos_token_ids(self) -> list[int]:
        return sorted(self.tokenizer.eos_token_ids) if self.tokenizer is not None else []

    def _eos_processors(self, ignore_eos: bool) -> list:
        return [ban_tokens(self.eos_token_ids)] if ignore_eos else []

    def generate_sync(self, prompt: str, max_tokens: int, ignore_eos: bool = False) -> RequestResult:
        """Reference greedy loop WITHOUT mlx-lm's one-step-ahead pipelining.

        Each decode step is evaluated before the next one is built, so no
        speculative step is left in flight when generation stops. Used as a
        control to attribute the end-of-generation cost of `generate()`.
        Same wired-limit context as `stream_generate`. Like stream_generate, it
        stops on end-of-sequence (unless ignore_eos), counts the EOS token in
        generation_tokens and leaves it out of the text.
        """
        from mlx_lm.generate import wired_limit
        from mlx_lm.models.cache import make_prompt_cache

        if self.model is None:
            raise RuntimeError("Call load() before generate_sync().")

        mx.reset_peak_memory()
        wall_start = time.time()
        start = time.perf_counter_ns()
        token_times_ms: list[float] = []
        processors = self._eos_processors(ignore_eos)
        eos = set(self.eos_token_ids)
        finish_reason = "length"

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
                token = tok.item()
                token_times_ms.append((time.perf_counter_ns() - start) / 1e6)
                if not ignore_eos and token in eos:
                    finish_reason = "stop"
                    break
                detok.add_token(token)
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
            finish_reason=finish_reason,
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

    def generate_patched(self, prompt: str, max_tokens: int, ignore_eos: bool = False) -> RequestResult:
        """generate() with mlx-lm's generate_step patched to skip the last pipelined step.

        See backends/mlx_patches.py; only one line of mlx-lm differs.
        """
        from customer_support_inference.backends.mlx_patches import skip_last_pipelined_step

        with skip_last_pipelined_step():
            return self.generate(prompt, max_tokens, ignore_eos)

    def generate(
        self,
        prompt: str,
        max_tokens: int,
        ignore_eos: bool = False,
        *,
        on_first_token: Callable[[int], None] | None = None,
    ) -> RequestResult:
        """Run one request through mlx-lm `stream_generate` (one-step-ahead pipelined)."""
        if self.model is None:
            raise RuntimeError("Call load() before generate().")
        gen_kwargs = {}
        if ignore_eos:
            gen_kwargs["logits_processors"] = self._eos_processors(True)

        mx.reset_peak_memory()
        wall_start = time.time()
        start = time.perf_counter_ns()
        token_times_ms: list[float] = []
        text = ""
        last = None

        for response in stream_generate(
            self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens, **gen_kwargs
        ):
            now = time.perf_counter_ns()
            if on_first_token is not None and not token_times_ms:
                on_first_token(now)
            token_times_ms.append((now - start) / 1e6)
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
