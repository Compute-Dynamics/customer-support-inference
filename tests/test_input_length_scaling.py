from customer_support_inference.benchmarks.input_length_scaling import (
    GRID,
    TOKENS,
    cells_for,
    replace_once,
    variant,
)

import pytest


def test_main_keeps_a_single_streaming_configuration_across_lengths():
    cells = cells_for("main", GRID, "callback")
    assert [length for length, _, _ in cells] == list(GRID)
    assert {(mode, size) for _, mode, size in cells} == {("callback", 2048)}
    assert TOKENS == 32


@pytest.mark.parametrize("mode", ["isolated", "first", "whole"])
def test_ablation_targets_the_installed_engine(mode):
    original_step = variant(mode)
    assert original_step.__name__ == "generate_step"


@pytest.mark.parametrize("source", ["missing", "ambiguous ambiguous"])
def test_instrumentation_rejects_missing_or_ambiguous_source_anchor(source):
    with pytest.raises(RuntimeError, match="Unexpected MLX-LM"):
        replace_once(source, "ambiguous", "instrumented")
