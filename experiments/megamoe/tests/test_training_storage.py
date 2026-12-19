"""CPU tests for the common BF16 and W8A8 training storage checks."""

import pytest

torch = pytest.importorskip("torch")

from deep_ep_experimental.megamoe.validation import validate_output_storage, validate_weight_grad_out


@pytest.mark.parametrize("collect", [False, True])
def test_outputs_cannot_share_input_storage_even_for_disjoint_views(collect):
    x, y, stats = [torch.empty(16) for _ in range(3)]
    for out, counts in ((x[8:], None), (y, x[8:]), (y[:8], y[8:])):
        with pytest.raises(ValueError):
            validate_output_storage((x[:8],), out, counts, collect_ranges=collect)
    ranges = validate_output_storage((x,), y, stats, collect_ranges=collect)
    assert len(ranges) == (3 if collect else 0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dw_may_share_a_slab_but_cannot_overlap_any_protected_storage(dtype):
    x, y, stats, plane, slab = [torch.empty(32, dtype=dtype) for _ in range(5)]
    weights = [torch.empty(8, dtype=torch.bfloat16) for _ in range(4)]
    ranges = validate_output_storage((x[:8],), y[:8], stats[:8], collect_ranges=True)

    def check(first):
        return validate_weight_grad_out(
            (first, *slab[8:].split(8)), dtype, weights, (plane[:8],), True, input_ranges=ranges,
        )

    assert check(slab[:8])[0].data_ptr() == slab.data_ptr()
    for bad in (x[8:16], y[8:16], stats[8:16], plane[8:16], slab[1:9]):
        with pytest.raises(ValueError, match="overlap"):
            check(bad)
    assert len(ranges) == 3
