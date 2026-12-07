from types import SimpleNamespace

import pytest

from customer_support_inference.benchmarks.memory_scaling import kv_state


def test_kv_state_reports_used_positions_and_reserved_bytes_separately():
    layer = SimpleNamespace(offset=257, keys=SimpleNamespace(shape=(1, 8, 512, 128)), nbytes=2_097_152)
    assert kv_state([layer] * 36) == {
        "positions": 257,
        "capacity": 512,
        "allocated_bytes": 75_497_472,
    }


def test_kv_state_rejects_mismatched_layer_offsets():
    keys = SimpleNamespace(shape=(1, 8, 512, 128))
    layers = [SimpleNamespace(offset=offset, keys=keys, nbytes=2_097_152) for offset in (256, 257)]
    with pytest.raises(ValueError, match="identical KV lengths"):
        kv_state(layers)
