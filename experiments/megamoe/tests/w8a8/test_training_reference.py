# Copyright (c) 2026, Lu Lu

from collections import Counter
from types import SimpleNamespace

import importlib
import threading
import pytest

torch = pytest.importorskip("torch")

reference = importlib.import_module("experiments.megamoe.tests.w8a8.training_reference")


@pytest.mark.parametrize("width,cancel,residual", [(256, 128, 64), (1792, 1024, 512), (3968, 2048, 512), (4096, 512, 1024)])
def test_dual_axis_dp_folds_each_row_in_fp32(width, cancel, residual):
    # The small residual would be lost if it were added before the cancelling pair.
    products = torch.zeros(9, width, dtype=torch.float32)
    products[:, :64] = 2.0**30
    products[:, cancel : cancel + 64] = -(2.0**30)
    # Every lane contributes a small exact integer after cancellation.
    values = (torch.arange(9 * 64).reshape(9, 64) % 13 + 1).float()
    products[:, residual : residual + 64] = values
    expected = values.sum(dim=1)
    for chunk in (1, 3, 8, 9):
        actual = torch.cat([reference._dual_axis_dp(rows) for rows in products.split(chunk)])
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def make_inputs(p_dtype):
    g = torch.Generator().manual_seed(39)
    x = torch.randn(33, 256, generator=g).to(torch.bfloat16) / 16
    return dict(
        x=x,
        dy=torch.randn(x.shape, generator=g).to(torch.bfloat16) / 16,
        p=torch.rand(33, 2, generator=g).to(p_dtype),
        w1=torch.randn(3, 512, 256, generator=g).to(torch.bfloat16) / 16,
        w2=torch.randn(3, 256, 256, generator=g).to(torch.bfloat16) / 16,
        ids=torch.tensor([[0, 3]] * 32 + [[1, 0]], dtype=torch.int32),
    )


@pytest.mark.parametrize("save_mode", ["mxfp8", "bf16", "none"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("weight_mode", ["1d", "2d"])
def test_reference_quantization_boundaries(monkeypatch, save_mode, dtype, weight_mode):
    calls = []
    block_calls = []
    inputs = make_inputs(getattr(torch, dtype))

    def quant(value):
        assert value.dtype == torch.bfloat16
        calls.append(value.detach().clone())
        return value, None

    def block_quant(value):
        block_calls.append(tuple(value.shape))
        return *quant(value), None

    def mm(left, right, *, output_dtype=torch.bfloat16):
        return (left[0].float() @ right[0].float().T).to(output_dtype)

    monkeypatch.setattr(reference, "feature_quant", quant)
    monkeypatch.setattr(reference, "block_quant", block_quant)
    monkeypatch.setattr(reference, "mx_matmul", mm)
    weight_quant = reference.weight_quantizer("1d") if weight_mode == "1d" else None
    result = reference.run_reference(
        inputs, "cpu", 0, save_mode=save_mode, swiglu_limit=0.015, weight_quant=weight_quant
    )
    assert result["dw1"].dtype == result["dw2"].dtype == torch.float32
    assert len(block_calls) == (8 if weight_mode == "2d" else 0)
    assert result["counts"].tolist() == [33, 1, 0]
    assert torch.count_nonzero(result["dw1"][2]) == torch.count_nonzero(result["dw2"][2]) == 0
    assert result["routes"][0]["slots"].tolist() == [0] * 32 + [1]
    assert result["routes"][1]["slots"].tolist() == [0]
    for route in result["routes"]:
        assert route["dp"].dtype == inputs["p"].dtype
        raw_do = inputs["dy"][route["rows"]]
        assert any(torch.equal(value, raw_do) for value in calls)
        shape = (256, (len(raw_do) + 63) // 64 * 64)
        assert any(
            value.shape == shape
            and torch.equal(value[:, : len(raw_do)], raw_do.T)
            and not torch.count_nonzero(value[:, len(raw_do) :])
            for value in calls
        )

    # Every nonempty expert uses K-feature groups for feature GEMMs and
    # independently padded K-token groups for the weight gradient GEMMs.
    shapes = Counter(tuple(t.shape) for t in calls)
    assert shapes[(512, 64)] == 2  # dZ.T in dW1, one per expert.
    assert (256, 512) in shapes  # W1.T for dX.


@pytest.mark.parametrize("limit", [0.0, 10.0])
def test_routed_forward_swiglu_bf16_rounding(limit):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    # H rounds to 6.9375 before weighting; weighting in FP32 first would give 2.640625.
    gate_up = torch.tensor([[3.0625, 2.375], [3.0625, -2.375]], dtype=torch.bfloat16, device="npu")
    h = reference._routed_forward_swiglu(gate_up, limit)
    assert h.dtype == torch.bfloat16
    hp = (h.float() * 0.37890625).bfloat16().cpu()
    assert torch.equal(hp, torch.tensor([[2.625], [-2.625]], dtype=torch.bfloat16))


@pytest.mark.parametrize("save_mode", ["mxfp8", "bf16", "none"])
@pytest.mark.parametrize("weight_mode", ["1d", "2d"])
def test_npu_training_reference(save_mode, weight_mode):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    result = reference.run_reference(
        make_inputs(torch.float32), "npu", 0, save_mode, 0.015,
        weight_quant=reference.weight_quantizer(weight_mode),
    )
    assert result["dw1"].dtype == result["dw2"].dtype == torch.float32
    assert result["counts"].tolist() == [33, 1, 0]
    for value in (result["dw1"], result["dw2"], *(r[k] for r in result["routes"] for k in ("y", "dx", "dp"))):
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value)


@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float32])
def test_shared_reference_wgrad_output_dtype(monkeypatch, grad_dtype):
    def quant(value):
        return value, None

    def mm(left, right, *, output_dtype=torch.bfloat16):
        return (left[0].float() @ right[0].float().T).to(output_dtype)

    monkeypatch.setattr(reference, "feature_quant", quant)
    monkeypatch.setattr(reference, "mx_matmul", mm)
    rng = torch.Generator().manual_seed(77)
    x, w1, w2, dy = (
        (torch.randn(shape, generator=rng) / 16).bfloat16()
        for shape in ((13, 64), (1, 128, 64), (1, 64, 64), (13, 64))
    )
    y, dx, dw1, dw2 = reference.run_shared_mx_reference(
        x, w1, w2, dy, 0.0, weight_quant=quant, weight_grad_dtype=grad_dtype
    )
    assert y.shape == dx.shape == x.shape
    assert y.dtype == dx.dtype == torch.bfloat16
    assert dw1.shape == w1.shape and dw2.shape == w2.shape
    assert dw1.dtype == dw2.dtype == grad_dtype
    if grad_dtype == torch.float32:
        assert torch.any(dw1 != dw1.bfloat16().float())
        assert torch.any(dw2 != dw2.bfloat16().float())


@pytest.mark.parametrize("save_gate_up", [False, True])
def test_shared_mx_adjoint_from_original_operands(monkeypatch, save_gate_up):
    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")

    # Feature- and token-axis quantizers deliberately differ for these 37 rows.
    def quant(value):
        padded = torch.nn.functional.pad(value.float(), (0, -value.shape[-1] % 32))
        blocks = padded.reshape(padded.shape[0], -1, 32)
        scale = blocks.abs().amax(-1, keepdim=True).clamp_min(0.01) / 7
        return ((blocks / scale).round() * scale).reshape_as(padded)[:, : value.shape[-1]]

    def quant_weight(weight):
        rows, width = weight.shape
        blocks = weight.float().reshape(rows // 32, 32, width // 32, 32)
        scale = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(0.01) / 7
        return ((blocks / scale).round() * scale).reshape_as(weight)

    def block_quant(weight):
        scale = torch.zeros(weight.shape[0], weight.shape[1] // 64, 2, dtype=torch.uint8)
        return quant_weight(weight), scale, None

    def mm(a, b):
        if isinstance(b, tuple):
            b = b[0]
        return (a @ b.T).bfloat16()

    monkeypatch.setattr(op, "_block_quant", block_quant)
    monkeypatch.setattr(reference, "feature_quant", quant)
    monkeypatch.setattr(reference, "mx_matmul", mm)
    monkeypatch.setattr(op, "_shared_operand", quant)
    monkeypatch.setattr(op, "_token_operand", lambda a: quant(torch.nn.functional.pad(a.T, (0, -a.shape[0] % 64))))
    monkeypatch.setattr(op, "_shared_matmul", mm)
    gen = torch.Generator().manual_seed(51)
    x, w1, w2, dy = (
        torch.randn(shape, generator=gen).bfloat16() for shape in ((37, 64), (1, 128, 64), (1, 64, 64), (37, 64))
    )
    for v in (x, w1, w2):
        v.requires_grad_()
    gate, up = (reference.SharedMXLinear.apply(x, w, quant_weight) for w in w1[0].chunk(2))

    def activate(g, u):
        return torch.nn.functional.silu(g.clamp(max=2.0)) * u.clamp(-2.0, 2.0)

    y = reference.SharedMXLinear.apply(activate(gate.float(), up.float()).bfloat16(), w2[0], quant_weight)
    expected = torch.autograd.grad(y, (x, w1, w2), dy)
    with torch.no_grad():
        actual = op.shared_expert_backward(x, w1, w2, torch.stack((gate, up)) if save_gate_up else None, dy, activate)
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("rows,padded", [(4095, 4096), (4096, 4096), (4097, 4160)])
def test_token_operand_padding(monkeypatch, rows, padded):
    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")
    x = torch.arange(rows * 64).reshape(rows, 64).bfloat16()
    monkeypatch.setattr(op, "_shared_operand", lambda tensor: tensor)
    if rows == padded:
        monkeypatch.setattr(torch.nn.functional, "pad", lambda *args: pytest.fail("zero-length padding"))
    actual = op._token_operand(x)
    assert actual.is_contiguous() and actual.shape == (64, padded)
    assert torch.equal(actual[:, :rows], x.T)
    assert actual[:, rows:].count_nonzero() == 0


@pytest.mark.parametrize("route_mode", ["mxfp8", "bf16", "none"])
@pytest.mark.parametrize("shared_save_type", ["bf16", "none", "mxfp8"])
@pytest.mark.parametrize("shared_mode", ["callback", "bf16", "mxfp8", "prepared"])
@pytest.mark.parametrize("use_prepared", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_autograd_shared_save_and_native_replay(
    monkeypatch, route_mode, shared_save_type, shared_mode, use_prepared, legacy
):
    """The backward plan receives source X, forward routes and the matching shared state."""
    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")
    save_shared = shared_save_type != "none"
    framework_backward = shared_mode == "callback"
    prepared_shared = None
    shared_block_inputs = []
    m = 3
    h = f = 64
    x = torch.ones(m, h, dtype=torch.bfloat16, requires_grad=True)
    p = torch.tensor([[0.25], [0.5], [0.75]], dtype=torch.bfloat16, requires_grad=True)
    ids = torch.zeros(m, 1, dtype=torch.int32)
    route_order = torch.tensor([2, 0, 1])
    w1, w2, sw1, sw2 = (
        torch.ones(shape, dtype=x.dtype, requires_grad=True)
        for shape in ((1, 2 * f, h), (1, h, f), (1, 2 * f, h), (1, h, f))
    )
    canonical = (w1, w2)
    if legacy:
        w1, w2 = (w.detach().transpose(-1, -2).contiguous().requires_grad_() for w in canonical)
    allocations = SimpleNamespace(remember=lambda tensors: None)

    def launch(owner, source, ids, prob, w1, w2, out, limit, save_z, save_dispatch, capture, shared, prepared, is_legacy):
        assert is_legacy == legacy
        assert save_z == route_mode and not save_dispatch
        routes = torch.zeros(m, 8, dtype=torch.int32)
        routes[:, 1] = route_order
        routes[:, 3] = prob.detach().flatten()[route_order].float().view(torch.int32)
        shared[3].fill_(42)
        if prepared_shared is not None:
            assert [t.data_ptr() for t in shared[4:]] == [t.data_ptr() for t in prepared_shared.forward]
        out.copy_(source)
        state = SimpleNamespace(
            counts=torch.tensor([m], dtype=torch.int32),
            routes=routes,
            gate_up=(torch.arange(2 * (m + 2) * f).view(2, m + 2, f).bfloat16() if route_mode == "bf16"
                     else torch.zeros(m, 2 * f + 2 * (f // 32), dtype=torch.uint8)),
        )
        return state, (prepared[0].forward_pair if use_prepared else (w1, w1)), allocations

    def backward(
        dy,
        packed_p,
        source,
        scale,
        maps,
        offsets,
        z,
        weights,
        limit,
        timer,
        inputs,
        shared,
        recompute,
        source_replay,
        token_pair,
        dispatch_bf16,
        udma_stages,
        transpose_weight_grad,
        *,
        fp32_weight_grad,
        weight_grad_out,
        token_pitch_rows,
    ):
        # Both dW output layouts use the internal 256-row scratch pitch.
        assert token_pitch_rows == 256
        assert fp32_weight_grad == (dw_dtype == torch.float32)
        assert tuple(w.data_ptr() for w in weight_grad_out) == tuple(w.data_ptr() for w in destinations[:2])
        assert transpose_weight_grad == legacy
        assert not dispatch_bf16
        assert source_replay and not token_pair
        assert scale is None and source.data_ptr() == x.data_ptr()
        assert torch.equal(maps[:, 1], route_order.int()) and offsets.tolist() == [0, m]
        assert torch.equal(packed_p, p.detach().flatten()[route_order])
        assert len(weights) == (6 if route_mode == "none" else 4)
        if use_prepared:
            expected = (*prepared[0].dgrad_pair, *prepared[1].dgrad_pair)
            if route_mode == "none":
                expected += prepared[0].forward_pair
            assert [w.data_ptr() for w in weights] == [w.data_ptr() for w in expected]
        else:
            assert [tuple(w.shape) for w in weights[:4]] == [(1, h, 2 * f)] * 2 + [(1, f, h)] * 2
        assert len(z) == {"mxfp8": 4, "bf16": 2, "none": 0}[route_mode]
        if route_mode == "bf16":
            assert all(t.dtype == torch.bfloat16 and t.shape == (m, f) and t.is_contiguous() for t in z)
            assert z[1][0, 0] == (m + 2) * f
        if framework_backward:
            assert not shared
        else:
            assert recompute == (not save_shared) and shared[0].data_ptr() == x.data_ptr()
            if shared_save_type == "mxfp8":
                assert shared[3].dtype == torch.uint8 and shared[3].shape == (2 * m * f + m * f // 16,)
            else:
                assert tuple(shared[3].shape) == (2, m, f)
            if save_shared:
                assert (shared[3] == 42).all()
            if shared_mode in ("mxfp8", "prepared"):
                assert len(shared) == (10 if save_shared else 12)
            if prepared_shared is not None:
                if not save_shared:
                    assert [t.data_ptr() for t in shared[6:8]] == [
                        t.data_ptr() for t in prepared_shared.forward[:2]
                    ]
                assert [t.data_ptr() for t in shared[-4:]] == [
                    t.data_ptr() for t in prepared_shared.dgrad
                ]
            assert shared[4].dtype == shared[5].dtype == dw_dtype
            if destinations:
                assert shared[4].data_ptr() == destinations[2].data_ptr()
                assert shared[5].data_ptr() == destinations[3].data_ptr()
            shared[4].fill_(4)
            shared[5].fill_(5)
        routed = weight_grad_out or tuple(torch.empty_like(w, dtype=dw_dtype) for w in (w1, w2))
        for grad in routed:
            grad.fill_(1.003)
        return dy, torch.ones_like(p), *routed, None

    monkeypatch.setattr(op, "_launch_forward", launch)
    monkeypatch.setattr(op, "_block_quant", lambda w: (w, w, w))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    stream = SimpleNamespace(record_event=lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device=None: stream), raising=False)
    if shared_mode == "mxfp8":
        def block_quant(weight):
            if weight.ndim == 3:
                assert not use_prepared
                return weight, weight, weight
            rows, width = weight.shape
            shared_block_inputs.append((rows, width))
            scale = torch.full((rows, width // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
            return weight.to(torch.float8_e4m3fn), scale, None

        monkeypatch.setattr(op, "_block_quant", block_quant)
    if shared_mode in ("mxfp8", "prepared"):
        def shared_activation(_):
            pytest.fail("unexpected activation operand in a fused shared launch")

        monkeypatch.setattr(op, "_shared_operand", shared_activation)
        monkeypatch.setattr(op, "_token_operand", shared_activation)
    if shared_mode == "prepared":
        from deep_ep_experimental.megamoe import prepare_shared_w8a8_weights

        def pair(rows, width):
            values = torch.arange(rows * width).to(torch.uint8).view(1, rows, width)
            scale_shape = (1, rows, width // 64, 2)
            scales = torch.arange(rows * width // 32).to(torch.uint8).view(scale_shape)
            return values.view(torch.float8_e4m3fn), scales.view(torch.float8_e8m0fnu)

        w1_dgrad = pair(h, 2 * f)
        prepared_shared = prepare_shared_w8a8_weights(
            op.PreparedW8A8Weight(pair(2 * f, h), w1_dgrad, stream, None),
            op.PreparedW8A8Weight(pair(h, f), pair(f, h), stream, None),
        )
        values, scales = prepared_shared.dgrad[:2]
        source_values = w1_dgrad[0][0].view(torch.uint8)
        source_scales = w1_dgrad[1][0].view(torch.uint8).flatten(1)
        assert torch.equal(values[:h].view(torch.uint8), source_values[:, :f])
        assert torch.equal(values[h:].view(torch.uint8), source_values[:, f:])
        assert torch.equal(scales[:h], source_scales[:, :f // 32])
        assert torch.equal(scales[h:], source_scales[:, f // 32:])

        sw1, sw2 = (
            torch.empty((), dtype=torch.float32).expand(w.shape).requires_grad_() for w in (sw1, sw2)
        )

        def unexpected_weight_quant(_):
            pytest.fail("prepared shared weights were requantized")

        monkeypatch.setattr(op, "_shared_weight_operand", unexpected_weight_quant)

    def start_external(source, w1, w2, z, dy, limit):
        assert source.data_ptr() == x.data_ptr()
        assert (z is not None) == save_shared
        if shared_save_type == "mxfp8":
            assert z.shape == (2, m, f) and z.dtype == torch.bfloat16
        elif save_shared:
            assert (z == 42).all()
        return lambda: (torch.ones_like(source), torch.full_like(w1, 4), torch.full_like(w2, 5))

    dw_dtype = torch.float32 if save_shared else torch.bfloat16
    destinations = tuple(torch.empty_like(w, dtype=dw_dtype) for w in (w1, w2, sw1, sw2)) if (
        route_mode == "none" and not framework_backward
    ) else ()
    owner = SimpleNamespace(
        _lock=threading.Lock(),
        _runtime=SimpleNamespace(ensure_alive=lambda: None, use_caller_stream=lambda: None),
        _prepare_w8a8_backward=lambda dy: SimpleNamespace(backward=backward),
        save_dispatched_x=False,
        dispatch_bf16=False,
        _udma_stages=0,
        dispatch_rebuilder=None,
        save_shared_gate_up=save_shared,
        shared_gmm1_save_type=shared_save_type,
        shared_precision="mxfp8" if shared_mode in ("mxfp8", "prepared") else "bf16",
        shared_backward=start_external if framework_backward else None,
        gmm1_save_type=route_mode,
        intermediate_hidden=f,
    )
    prepared = None
    if use_prepared:
        w1, w2 = (w.detach().float().requires_grad_() for w in (w1, w2))

        def snapshot(w):
            forward = w.detach().bfloat16()
            dgrad = forward.transpose(-1, -2).contiguous()
            return op.PreparedW8A8Weight((forward, forward), (dgrad, dgrad), stream, None)

        prepared = tuple(snapshot(w) for w in canonical)
        if shared_mode != "mxfp8":
            monkeypatch.setattr(op, "_block_quant", lambda _: pytest.fail("prepared routed weights were requantized"))
    if prepared_shared is not None:
        owner.hidden, owner.num_experts, owner.num_shared_experts, owner.num_topk = h, 1, 1, 1
        owner.num_max_tokens_per_rank, owner._device = m, x.device
        owner._runtime.world_size = 1
        owner._prepare = lambda _: None
        owner.shared_forward = None
        y, _ = op.run(
            torch.empty_like(x), x, ids, p, w1, w2, owner, None, None, sw1, sw2, prepared,
            weight_grad_dtype=dw_dtype, weight_grad_out=destinations or None, prepared_shared=prepared_shared,
        )
    else:
        y, _ = op.W8A8Function.apply(
            owner, 0.0, x, ids, p, w1, w2, torch.empty_like(x), sw1, sw2, prepared, dw_dtype, destinations, None,
        )
    if use_prepared:
        assert not any(t is w1 or t is w2 for t in y.grad_fn.saved_tensors)
        with torch.no_grad():
            w1.zero_()
            w2.zero_()
    owner.shared_backward = None
    grads = torch.autograd.grad(y, (x, p, w1, w2, sw1, sw2), torch.ones_like(y), allow_unused=True)
    if shared_mode == "mxfp8":
        recompute_shapes = [] if save_shared else [(2 * f, h)]
        assert shared_block_inputs == [(2 * f, h), (h, f), *recompute_shapes, (2 * h, f), (f, h)]
    assert (grads[0] == (2 if framework_backward else 1)).all()
    assert (grads[1] == 1).all()
    if destinations:
        assert grads[2:] == (None, None, None, None)
        dw1, dw2, dsw1, dsw2 = destinations
        assert all(grad.dtype == dw_dtype for grad in destinations)
    else:
        dw1, dw2, dsw1, dsw2 = grads[2:]
        assert dw1.stride() == w1.stride() and dw2.stride() == w2.stride()
    for grad, expected in zip((dw1, dw2, dsw1, dsw2), (1.003, 1.003, 4, 5), strict=True):
        stored = torch.tensor(expected, dtype=dw_dtype).to(grad.dtype)
        assert (grad == stored).all()


@pytest.mark.parametrize(("requested_dtype", "destination_dtype", "expected_dtype"), [
    (None, None, torch.float32),
    (torch.bfloat16, None, torch.bfloat16),
    (torch.float32, None, torch.float32),
    (None, torch.bfloat16, torch.bfloat16),
    (None, torch.float32, torch.float32),
    (torch.float32, torch.bfloat16, None),
])
@pytest.mark.parametrize("counts", [(2,), (1, 0, 1)])
def test_training_selects_native_weight_grad_dtype(monkeypatch, requested_dtype, destination_dtype, expected_dtype, counts):
    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")
    x = torch.ones(2, 64, dtype=torch.bfloat16, requires_grad=True)
    experts = len(counts)
    ids = torch.tensor([[0], [experts - 1]], dtype=torch.int32)
    p = torch.ones(2, 1, dtype=x.dtype)
    weights = (
        torch.ones(experts, 128, 64, dtype=x.dtype, requires_grad=True),
        torch.ones(experts, 64, 64, dtype=x.dtype, requires_grad=True),
    )
    destinations = None if destination_dtype is None else tuple(
        torch.empty_like(weight, dtype=destination_dtype) for weight in weights
    )
    observed = []

    def backward(dy, _packed_p, *args, fp32_weight_grad, weight_grad_out, token_pitch_rows):
        # One 256-byte pitch per nonempty expert, even with an empty middle expert.
        assert token_pitch_rows == (256 if experts == 1 else 512)
        observed.append(fp32_weight_grad)
        native_dtype = torch.float32 if fp32_weight_grad else torch.bfloat16
        assert all(actual is expected for actual, expected in zip(weight_grad_out, destinations or (), strict=True))
        routed = weight_grad_out or tuple(torch.empty_like(weight, dtype=native_dtype) for weight in weights)
        for grad in routed:
            grad.fill_(1.003)
        return dy, torch.ones_like(p), *routed, None

    buffer = SimpleNamespace(
        hidden=64,
        intermediate_hidden=64,
        num_experts=experts,
        num_shared_experts=0,
        num_topk=1,
        num_max_tokens_per_rank=2,
        _device=x.device,
        _lock=threading.Lock(),
        _prepare=lambda _: None,
        _runtime=SimpleNamespace(world_size=1, ensure_alive=lambda: None, use_caller_stream=lambda: None),
        _prepare_w8a8_backward=lambda _: SimpleNamespace(backward=backward),
        save_dispatched_x=False,
        dispatch_rebuilder=None,
        dispatch_bf16=False,
        gmm1_save_type="none",
        _udma_stages=0,
    )

    def launch(owner, source, ids, prob, w1, w2, out, *args):
        routes = torch.zeros(2, 8, dtype=torch.int32)
        routes[:, 3] = prob.flatten().float().view(torch.int32)
        out.copy_(source)
        state = SimpleNamespace(counts=torch.tensor(counts, dtype=torch.int32), routes=routes)
        return state, (w1, w1), SimpleNamespace(remember=lambda _: None)

    monkeypatch.setattr(op, "_launch_forward", launch)
    monkeypatch.setattr(op, "_block_quant", lambda w: (w, w, w))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    stream = SimpleNamespace(record_event=lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: stream), raising=False)
    args = (torch.empty_like(x), x, ids, p, *weights, buffer, None, None)
    options = dict(weight_grad_dtype=requested_dtype, weight_grad_out=destinations)
    if expected_dtype is None:
        with pytest.raises(ValueError, match="requested dW dtype"):
            op.run(*args, **options)
        return
    y, _ = op.run(*args, **options)
    grads = torch.autograd.grad(y, weights, torch.ones_like(y), allow_unused=True)
    assert observed == [expected_dtype == torch.float32]
    if destinations is None:
        assert all(grad.dtype == torch.bfloat16 for grad in grads)
    else:
        assert grads == (None, None)
        assert all(grad.dtype == expected_dtype and (grad == 1.003).all() for grad in destinations)


def test_weight_grad_out_allows_disjoint_views():
    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")
    slab = torch.empty(16, dtype=torch.float32)
    first, second = slab.split(8)
    weights = tuple(torch.empty(8, dtype=torch.bfloat16) for _ in range(2))
    assert op._validate_weight_grad_out((first, second), slab.dtype, weights, weights, False) == (first, second)
    with pytest.raises(ValueError, match="overlap"):
        op._validate_weight_grad_out((first, slab[4:12]), slab.dtype, weights, weights, False)
    with pytest.raises(ValueError, match="requested dW dtype"):
        op._validate_weight_grad_out((first, second), torch.bfloat16, weights, weights, False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prepare_1d_weights_preserves_both_quantization_axes(monkeypatch, dtype):
    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")
    stream = SimpleNamespace(record_event=object)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: stream), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)

    def cpu_quant(value):
        blocks = value.float().reshape(*value.shape[:-1], -1, 32)
        exp = (blocks.abs().amax(dim=-1) / 448.0).log2().ceil().clamp_min(-127)
        data = (blocks * torch.exp2(-exp[..., None])).reshape_as(value).to(torch.float8_e4m3fn)
        scale = (exp + 127).byte().reshape(*value.shape[:-1], -1, 2).view(torch.float8_e8m0fnu)
        return data, scale

    monkeypatch.setattr(op, "_quantize", cpu_quant)
    weights = [torch.randn(shape).to(dtype).requires_grad_() for shape in ((3, 256, 64), (3, 64, 128))]
    for master, packed in zip(weights, op.prepare_weights(*weights, "1d")):
        for source, pair in ((master, packed.forward_pair), (master.transpose(-1, -2), packed.dgrad_pair)):
            for tensor, expected in zip(pair, cpu_quant(source.bfloat16())):
                assert torch.equal(tensor.view(torch.uint8), expected.view(torch.uint8))
                assert isinstance(tensor, torch.nn.Parameter)
                assert not tensor.requires_grad


@pytest.mark.parametrize("mode", ["2d", "1d"])
@pytest.mark.parametrize("legacy", [False, True])
def test_prepare_weights_per_phase(monkeypatch, mode, legacy):
    from deep_ep_experimental.megamoe import prepare_w8a8_weights

    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")
    stream = SimpleNamespace(record_event=object)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: stream), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    calls, allocations = [], []
    new_empty = torch.Tensor.new_empty

    def track_allocation(weight, shape, **kwargs):
        allocations.append(shape)
        return new_empty(weight, shape, **kwargs)

    def quantize(matrix):
        n, k = matrix.shape
        calls.append((n, k))
        q = matrix.to(torch.float8_e4m3fn)
        raw = torch.arange(n * k // 32).byte()
        scale = raw.view(n, k // 64, 2).view(torch.float8_e8m0fnu)
        if mode == "1d":
            return q, scale
        scale_t = raw.flip(0).view(n // 64, k, 2).view(torch.float8_e8m0fnu)
        return q, scale, scale_t

    monkeypatch.setattr(torch.Tensor, "new_empty", track_allocation)
    monkeypatch.setattr(op, "_block_quant" if mode == "2d" else "_quantize", quantize)
    weights = [torch.randn(shape) for shape in ((2, 384, 128), (2, 128, 192))]
    if legacy:
        weights = [w.transpose(-1, -2).contiguous() for w in weights]
    complete = prepare_w8a8_weights(*weights, weight_quant=mode)
    for phase in ("both", "forward", "backward", "backward_recompute"):
        calls.clear()
        allocations.clear()
        packed = prepare_w8a8_weights(*weights, weight_quant=mode, phase=phase)
        expected_shapes = []
        for i, (full, actual) in enumerate(zip(complete, packed, strict=True)):
            forward = phase in ("both", "forward") or (phase == "backward_recompute" and i == 0)
            for want, pair, ref in (
                (forward, actual.forward_pair, full.forward_pair),
                (phase != "forward", actual.dgrad_pair, full.dgrad_pair),
            ):
                if not want:
                    assert pair is None
                    continue
                for value, expected in zip(pair, ref, strict=True):
                    assert torch.equal(value.view(torch.uint8), expected.view(torch.uint8))
                    expected_shapes.append(tuple(expected.shape))
        assert Counter(allocations) == Counter(expected_shapes)
        # 2D runs once per source matrix even for a transpose-only request.
        matrices = [w.shape[1:] for w in weights] if mode == "2d" else [s[1:] for s in expected_shapes if len(s) == 3]
        assert Counter(calls) == Counter(matrices * 2)
    with pytest.raises(ValueError, match="phase"):
        prepare_w8a8_weights(*weights, phase="invalid")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["2d", "1d"])
@pytest.mark.parametrize("legacy", [False, True])
def test_prepared_weights_match_independent_transpose(dtype, mode, legacy):
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    from deep_ep_experimental.megamoe import prepare_w8a8_weights
    from experiments.megamoe.tests.w8a8.block_weights import block_quant

    weights = [torch.randn(shape).to(dtype).npu().transpose(-1, -2) for shape in ((3, 64, 256), (3, 128, 64))]
    inputs = [w.transpose(-1, -2).contiguous() for w in weights] if legacy else weights
    options = {} if mode == "2d" else {"weight_quant": "1d"}
    for weight, packed in zip(weights, prepare_w8a8_weights(*inputs, **options)):
        for matrix, pair in ((weight, packed.forward_pair), (weight.transpose(-1, -2), packed.dgrad_pair)):
            matrix = matrix.bfloat16().contiguous()
            if mode == "2d":
                q, scale, _ = block_quant(matrix)
            else:
                q, scale = torch_npu.npu_dynamic_mx_quant(
                    matrix, axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn, scale_alg=1
                )
            for actual, expected in zip(pair, (q, scale)):
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
