"""Scheduling checks for the shared W8A8 backward inputs."""

import pytest


@pytest.mark.parametrize("workers", [2, 24, 40, 64, 72])
@pytest.mark.parametrize("tiles_per_group", [256, 3584, 7168])
def test_dy_producer_intervals(workers, tiles_per_group):
    # Replay QuantizeFeatures: a tile is one packet row or 256 planar values.
    # A tile range can straddle M256 boundaries and workers need not divide M.
    for groups in (1, 3, 11, 16, 17, 32, 65, 256):
        tiles = tiles_per_group * groups
        owners = [[] for _ in range(groups)]
        for worker in range(workers):
            begin = worker * tiles // workers
            end = (worker + 1) * tiles // workers
            touched = range(begin // tiles_per_group, (end - 1) // tiles_per_group + 1)
            first = worker * groups // workers
            last = ((worker + 1) * groups - 1) // workers
            assert touched == range(first, last + 1)
            for g in touched:
                owners[g].append(worker)
        for g, actual in enumerate(owners):
            first = g * workers // groups
            last = ((g + 1) * workers - 1) // groups
            assert actual == list(range(first, last + 1))


def test_quantization_modes():
    pytest.importorskip("torch")
    from deep_ep_experimental.megamoe._w8a8 import _shared_quant_mode as mode

    for m, h in ((4096, 3584), (8192, 3584), (4096, 7168), (768, 1024)):
        assert mode((m, h), False, False, False) == (True, True)
        assert mode((m, h), False, False, True) == (True, False)
        assert mode((m, h), True, False, False) == (True, False)
        assert mode((m, h), False, True, False) == (False, False)
    assert mode((576, 1024), False, False, False) == (True, False)
    assert mode((512, 1088), False, False, False) == (True, False)
    assert mode((513, 1024), False, False, False) == (False, False)


@pytest.mark.parametrize("h,f", [(128, 64), (192, 64)])
@pytest.mark.parametrize("megatron", [False, True])
def test_unprepared_shared_master(monkeypatch, h, f, megatron):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from deep_ep_experimental.megamoe import _w8a8 as op

    # W1 is square for h == 2*f. Only W2 identifies the direction.
    canonical = tuple(torch.arange(n * k).reshape(1, n, k).to(torch.bfloat16)
                      for n, k in ((2 * f, h), (h, f)))
    masters = tuple(t.transpose(1, 2).contiguous() if megatron else t for t in canonical)
    owner = SimpleNamespace(num_shared_experts=1, hidden=h, shared_precision="mxfp8",
                            shared_forward=None, shared_backward=None)

    def match(t, shape, types, name, contiguous):
        assert t.shape == shape and t.dtype in types and (not contiguous or t.is_contiguous()), name

    op.validate_shared(owner, *masters, match, None)
    monkeypatch.setattr(op, "shared_buffer", lambda *args: None)
    monkeypatch.setattr(op, "_shared_weight_operand", lambda t: (t, None))
    operands = op._shared_forward_inputs(torch.empty(8, h), *masters, owner, None)
    w1, w2 = op._canonical_shared_weights(*masters)
    for i, tensor in enumerate((w1, w2)):
        assert operands[i + 1] is masters[i]
        assert torch.equal(operands[4 + 2 * i], canonical[i])
        assert torch.equal(tensor, canonical[i])
    gate, up = canonical[0][0].chunk(2)
    assert torch.equal(op._shared_w1_transposed(w1)[0], torch.cat((gate.T, up.T)))
    if megatron:
        owner.shared_backward = object()
        with pytest.raises(ValueError, match="Megatron"):
            op.validate_shared(owner, *masters, match, None)
