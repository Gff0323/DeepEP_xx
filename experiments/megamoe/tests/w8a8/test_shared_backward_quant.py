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


@pytest.mark.parametrize("cores", [1, 12, 24, 32, 36])
@pytest.mark.parametrize("f", [64, 320, 1792, 2304])
def test_shared_recompute_precedes_dhp_release(cores, f):
    # The AIV activation stage waits only for the row's dHp tiles. Each of
    # their producers must first have completed the same Gate and Up tile.
    for m in (1, 63, 64, 65, 255, 256, 257, 513, 4096, 8192):
        side = ((m + 255) // 256) * ((f + 255) // 256)
        up = (side + cores - 1) // cores * cores
        for core in range(cores):
            jobs = range(core, up + side, cores)
            dhp = list(range(core, side, cores))
            assert [job for job in jobs if job < side] == dhp
            assert [job - up for job in jobs if job >= up] == dhp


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
