"""The ablation patch changes exactly one line of mlx-lm and is fully reversible."""

import importlib
import inspect

mlx_generate = importlib.import_module("mlx_lm.generate")

from customer_support_inference.backends import mlx_patches


def _changed_lines(diff: str) -> tuple[list[str], list[str]]:
    lines = diff.splitlines()
    removed = [x for x in lines if x.startswith("-") and not x.startswith("---")]
    added = [x for x in lines if x.startswith("+") and not x.startswith("+++")]
    return removed, added


def test_patch_changes_exactly_one_line():
    removed, added = _changed_lines(mlx_patches.patch_diff())
    assert removed == ["-" + mlx_patches.ORIGINAL_LINE.rstrip("\n")]
    assert added == ["+" + mlx_patches.PATCHED_LINE.rstrip("\n")]


def test_patched_function_has_the_same_signature():
    patched = mlx_patches.build_patched_generate_step()
    assert inspect.signature(patched) == inspect.signature(mlx_patches._ORIGINAL_GENERATE_STEP)
    assert patched is not mlx_patches._ORIGINAL_GENERATE_STEP


def test_context_manager_swaps_and_restores_the_original():
    original = mlx_generate.generate_step
    with mlx_patches.skip_last_pipelined_step():
        assert mlx_generate.generate_step is not original
    assert mlx_generate.generate_step is original


def test_original_is_restored_after_an_exception():
    original = mlx_generate.generate_step
    try:
        with mlx_patches.skip_last_pipelined_step():
            raise ValueError("boom")
    except ValueError:
        pass
    assert mlx_generate.generate_step is original
