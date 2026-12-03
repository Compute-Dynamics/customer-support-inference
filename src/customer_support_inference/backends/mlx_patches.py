"""One-line patch of mlx-lm's `generate_step`, applied at runtime for ablations.

mlx-lm (0.32.2) builds and launches the computation of token n+1 before
returning token n:

    if n != max_tokens:
        next_y, next_logprobs = _step(y)
        mx.async_eval(next_y, next_logprobs)

When token n is the last one allowed by `max_tokens`, that launched step is
never used, and `stream_generate` still waits for it in `mx.synchronize()`.
The patch skips the launch in exactly that case and changes nothing else:

    if max_tokens < 0 or n + 1 < max_tokens:

(max_tokens < 0 keeps the "no limit" mode.) The patch cannot help when
generation stops on end-of-sequence: the engine only knows a token is EOS
after computing it.

Caveat for an upstream fix (not exercised by stream_generate): when
generate_step is consumed directly with max_tokens=1 and resumed after its
single yield, `next_y` is unbound. stream_generate never resumes it.
"""

from __future__ import annotations

import contextlib
import difflib
import importlib
import inspect

# Not `import mlx_lm.generate`: the mlx_lm package exports a *function* named
# `generate` that shadows the submodule attribute.
mlx_generate = importlib.import_module("mlx_lm.generate")

ORIGINAL_LINE = "            if n != max_tokens:\n"
PATCHED_LINE = "            if max_tokens < 0 or n + 1 < max_tokens:\n"

_ORIGINAL_GENERATE_STEP = mlx_generate.generate_step


def patched_source() -> tuple[str, str]:
    """Return (original source, patched source); raise if the target line is not unique."""
    original = inspect.getsource(_ORIGINAL_GENERATE_STEP)
    count = original.count(ORIGINAL_LINE)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one '{ORIGINAL_LINE.strip()}' in generate_step, found {count}; "
            "the installed mlx-lm version differs from the one this patch targets."
        )
    return original, original.replace(ORIGINAL_LINE, PATCHED_LINE)


def patch_diff() -> str:
    original, patched = patched_source()
    return "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True), patched.splitlines(keepends=True),
            "mlx_lm/generate.py (generate_step)", "patched", n=2,
        )
    )


def build_patched_generate_step():
    """Compile the patched function with the same globals as the original module."""
    _, patched = patched_source()
    namespace = dict(vars(mlx_generate))
    # dont_inherit: do not apply this module's `from __future__ import annotations`
    # to the patched function, so it differs from the original by one line only.
    code = compile(patched, mlx_generate.__file__ + " [patched]", "exec", dont_inherit=True)
    exec(code, namespace)
    return namespace["generate_step"]


_PATCHED = None


@contextlib.contextmanager
def skip_last_pipelined_step():
    """Within the block, stream_generate uses the patched generate_step."""
    global _PATCHED
    if _PATCHED is None:
        _PATCHED = build_patched_generate_step()
    mlx_generate.generate_step = _PATCHED
    try:
        yield
    finally:
        mlx_generate.generate_step = _ORIGINAL_GENERATE_STEP
