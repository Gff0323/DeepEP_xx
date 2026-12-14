"""Exercise per-call W8A8 weight lifetimes with real CPU autograd and a stand-in native plan."""

import gc
import importlib
import threading
import weakref
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
api = importlib.import_module("deep_ep_experimental.megamoe.api")
op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")

H, F = 192, 64


def _prepared(stream, shared):
    def pair(n, k):
        return (
            torch.empty((1, n, k), dtype=torch.float8_e4m3fn),
            torch.empty((1, n, k // 64, 2), dtype=torch.float8_e8m0fnu),
        )

    def weight(n, k):
        return op.PreparedW8A8Weight(pair(n, k), pair(k, n), stream, object())

    routed = (weight(2 * F, H), weight(H, F))
    if not shared:
        return routed, None

    def native(n, k):
        q, scale = pair(n, k)
        return q[0], scale.view(torch.uint8).reshape(n, k // 32)

    return routed, op.PreparedSharedW8A8Weights(
        (*native(2 * F, H), *native(H, F)), (*native(2 * H, F), *native(F, H)), stream, object()
    )


@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("with_shared,shared_recompute", [(False, False), (True, False), (True, True)])
def test_deferred_prepared_weights(monkeypatch, recompute, with_shared, shared_recompute):
    waits, calls = [], []
    stream = SimpleNamespace(wait_event=waits.append, record_event=lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device=None: stream), raising=False)
    monkeypatch.setattr(api, "SymmBuffer", SimpleNamespace)
    extension = SimpleNamespace(_StreamAllocations=lambda: SimpleNamespace(remember=lambda tensors: None))
    monkeypatch.setattr(op, "_extension", lambda: extension)
    monkeypatch.setattr(op, "_shared_operand", lambda x: (x, x))
    monkeypatch.setattr(op, "_token_operand", lambda x: (x, x))

    def forward(x, ids, p, q1, q2, s1, s2, out, *args):
        out.copy_(x)
        return SimpleNamespace(
            counts=torch.tensor([len(x)], dtype=torch.int32),
            routes=torch.zeros(len(x), 8, dtype=torch.int32),
            gate_up=torch.zeros(len(x), 2 * F + F // 16, dtype=torch.uint8),
        )

    def backward(dy, p, x, scales, maps, offsets, z, weights, limit, capture, inputs, shared, *args,
                 weight_grad_out, **kw):
        # Only the current microbatch's backward operands may reach this launch.
        routed, local = current
        assert {w.ready for w in routed}.issubset(waits)
        expected = (*routed[0].dgrad_pair, *routed[1].dgrad_pair)
        if recompute:
            expected += routed[0].forward_pair
        assert [v.data_ptr() for v in weights] == [v.data_ptr() for v in expected]
        assert bool(z) != recompute
        if with_shared:
            assert local.ready in waits
            assert len(shared) == (20 if shared_recompute else 16)
            if shared_recompute:
                assert [v.data_ptr() for v in shared[8:10]] == [v.data_ptr() for v in local.forward[:2]]
            assert [v.data_ptr() for v in shared[-8:-4]] == [v.data_ptr() for v in local.dgrad]
        for grad in (*weight_grad_out, *shared[4:6]):
            grad.fill_(calls[-1])
        return dy, torch.ones_like(p), *weight_grad_out, None

    buf = SimpleNamespace(
        _runtime=SimpleNamespace(world_size=1, ensure_alive=lambda: None, use_caller_stream=lambda: stream),
        _plan=SimpleNamespace(training_forward=forward), _prepare=lambda bs: None, _device=torch.device("cpu"),
        _prepare_w8a8_backward=lambda dy: SimpleNamespace(backward=backward), _lock=threading.Lock(),
        _w8a8_training=True, flexbal=False, _udma_stages=31, save_dispatched_x=False, dispatch_rebuilder=None, dispatch_bf16=False,
        hidden=H, intermediate_hidden=F, num_experts=1, num_topk=1, num_max_tokens_per_rank=2,
        topk_idx=torch.zeros(2, 1, dtype=torch.int32), topk_weights=torch.ones(2, 1, dtype=torch.bfloat16),
        shared_precision="mxfp8", num_shared_experts=int(with_shared), shared_forward=None, shared_backward=None,
        save_shared_gate_up=not shared_recompute, gmm1_save_type="none" if recompute else "mxfp8",
    )
    x = torch.ones(2, H, dtype=torch.bfloat16, requires_grad=True)
    params = [torch.empty(1, n, k) for n, k in [(2 * F, H), (H, F)] * (1 + int(with_shared))]
    current = None

    def launch(index, override=None):
        def provider():
            nonlocal current
            calls.append(index)
            new_routed, new_shared = _prepared(object(), with_shared)
            if not recompute:
                new_routed = tuple(w._replace(forward_pair=None) for w in new_routed)
            if new_shared and not shared_recompute:
                new_shared = new_shared._replace(forward=())
            current = new_routed, new_shared
            return current

        routed, local = _prepared(stream, with_shared)
        if index == 1:
            routed = tuple(w._replace(dgrad_pair=None) for w in routed)
            if with_shared:
                # The shared expert has the same dimensions and uses its own forward-only pack.
                shared_pair, _ = _prepared(stream, False)
                local = api.prepare_shared_w8a8_weights(*(w._replace(dgrad_pair=None) for w in shared_pair))
                assert not local.dgrad
        tensors = [v for w in routed for v in w.forward_pair + (w.dgrad_pair or ())]
        if local:
            tensors += [*local.forward, *local.dgrad]
        destinations = tuple(torch.empty_like(w) for w in params)
        y = torch.empty_like(x)
        api.fp8_fp4_mega_moe(
            y, *params[:2], buf, *params[2:], x=x, prepared_weights=routed, prepared_shared_weights=local,
            backward_weights_provider=override or provider, weight_grad_out=destinations,
        )
        saved = {t.data_ptr() for t in y.grad_fn.saved_tensors if t is not None}
        assert all(t.data_ptr() not in saved for t in tensors)
        return index, y, destinations, [weakref.ref(t) for t in tensors]

    batches = [launch(1), launch(2)]
    gc.collect()
    assert not calls
    assert all(ref() is None for *_, refs in batches for ref in refs)
    for index, y, destinations, _ in reversed(batches):
        waits.clear()
        (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
        assert torch.equal(dx, torch.ones_like(x))
        assert all(torch.all(dw == index) for dw in destinations)
    assert calls == [2, 1]

    _, y, _, _ = launch(3, override=lambda: (None, None))
    with pytest.raises(ValueError, match="backward_weights_provider"):
        torch.autograd.grad(y, x, torch.ones_like(y))


@pytest.mark.parametrize("recompute", [False, True])
def test_shared_backward_pack_needs_only_consumed_directions(monkeypatch, recompute):
    stream = SimpleNamespace(record_event=object)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: stream), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    (w1, w2), _ = _prepared(stream, False)
    complete = api.prepare_shared_w8a8_weights(w1, w2)
    packed = api.prepare_shared_w8a8_weights(
        w1 if recompute else w1._replace(forward_pair=None), w2._replace(forward_pair=None),
    )
    assert len(packed.forward) == (2 if recompute else 0)
    if recompute:
        assert [t.data_ptr() for t in packed.forward] == [t.data_ptr() for t in complete.forward[:2]]
    for actual, expected in zip(packed.dgrad, complete.dgrad, strict=True):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
