# Copyright (c) 2026, FlexBal contributors

"""Host unit tests for asynchronous MoonEP grad_reduce scheduling and FlexBal wiring."""

from __future__ import annotations

import contextlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import api_test_support
from api_test_support import DTYPES, Tensor, quantized_backend as quantized_backend
from deep_ep_experimental.megamoe import AsyncGradReduceScheduler, api


def _make_fake_torch(monkeypatch, events, stream_state):
    class FakeEvent:
        _next_id = 1

        def __init__(self):
            self.id = FakeEvent._next_id
            FakeEvent._next_id += 1
            self.recorded_on = None

        def record(self, stream=None):
            target = stream or stream_state["current"]
            self.recorded_on = target
            events.append(("event_record", self.id, target.name))

    class FakeStream:
        def __init__(self, device=None, name="async"):
            self.device = device
            self.name = name

        def wait_stream(self, other):
            events.append(("wait_stream", self.name, other.name))

        def wait_event(self, evt):
            events.append(("wait_event", self.name, evt.id))

        def record_event(self):
            evt = FakeEvent()
            evt.record(self)
            return evt

    main_stream = FakeStream(device="npu:0", name="main")
    stream_state["current"] = main_stream
    stream_state["main"] = main_stream
    stream_state["created"] = []

    def make_stream(device=None):
        s = FakeStream(device=device, name=f"reduce_{len(stream_state['created'])}")
        stream_state["created"].append(s)
        return s

    @contextlib.contextmanager
    def stream_ctx(stream):
        prev = stream_state["current"]
        stream_state["current"] = stream
        events.append(("enter_stream", stream.name))
        try:
            yield
        finally:
            stream_state["current"] = prev
            events.append(("exit_stream", stream.name))

    def tensor_ctor(data, dtype=None, device="npu:0"):
        arr = np.asarray(data, dtype=DTYPES[dtype])
        return Tensor(arr, dtype, device)

    fake_npu = SimpleNamespace(
        Stream=make_stream,
        Event=FakeEvent,
        stream=stream_ctx,
        current_device=lambda: 0,
        current_stream=lambda device=None: stream_state["current"],
    )
    class _NoGrad(contextlib.ContextDecorator):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_torch = SimpleNamespace(
        **{name: name for name in DTYPES},
        device=api_test_support.Device,
        Tensor=Tensor,
        Stream=FakeStream,
        Event=FakeEvent,
        tensor=tensor_ctor,
        empty=lambda shape, dtype, device: Tensor(np.empty(shape, dtype=DTYPES[dtype]), dtype, device),
        zeros=lambda shape, dtype, device: Tensor(np.zeros(shape, dtype=DTYPES[dtype]), dtype, device),
        empty_like=lambda t, dtype: Tensor(np.empty(t.shape, dtype=DTYPES[dtype]), dtype, t.device),
        cat=lambda tensors, dim: Tensor(
            np.concatenate([t.data for t in tensors], axis=dim), tensors[0].dtype, tensors[0].device
        ),
        npu=fake_npu,
        distributed=sys.modules["torch.distributed"],
        inference_mode=lambda _: contextlib.nullcontext(),
        no_grad=_NoGrad,
        is_grad_enabled=lambda: True,
        autograd=SimpleNamespace(graph=SimpleNamespace(increment_version=lambda *a, **kw: None)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.autograd", fake_torch.autograd)
    monkeypatch.setitem(sys.modules, "torch.autograd.function", SimpleNamespace(once_differentiable=lambda fn: fn))
    monkeypatch.setattr(api, "npu_api", lambda: fake_npu)
    return fake_torch, fake_npu, main_stream


def _patch_flexbal_symm_buffer(backend, monkeypatch, world=4, home=2, hidden=1024, ffn=256):
    def gather(output, value, **kwargs):
        output[:] = [value] * world

    backend.dist.get_world_size = lambda _: world
    backend.dist.all_gather_object = gather
    backend.ext.w8a8_training_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_backward_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_default_udma_stages = 31
    backend.ext.training_udma_qps = Mock(return_value=32)
    backend.ext.w8a8_balance_protocol = 5
    backend.ext.bf16_balance_buffer_size = Mock(return_value=8 << 20)
    backend.ext.rank_planner_window_size = Mock(return_value=8192)
    backend.ext.grad_reduce_targets = Mock()
    backend.ext.W8A8BackwardPlan = Mock()

    balance_mock = Mock()
    balance_mock.aic_workers = 16
    balance_mock.grad1_offset = Mock(side_effect=lambda b: 0x10000 + b * 0x100000)
    balance_mock.grad2_offset = Mock(side_effect=lambda b: 0x90000 + b * 0x100000)
    backend.ext.BalancePlan = Mock(return_value=balance_mock)

    arena = Mock()
    arena.size = 6 * home * hidden * ffn * 33 // 32
    arena.local_address.return_value = 0x100000
    arena.symmetric_address.return_value = 0x400000
    native = api.require_native("MegaMoE")
    native._SymmetricWeightArena = Mock(return_value=arena)
    native.megamoe_workspace_address = Mock(return_value=0x8000000)
    monkeypatch.setattr(api, "require_native", lambda _: native)

    runtime_cls = api._MegaRuntime

    class FakeRuntime(runtime_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rank = 1
            self.world_size = world

    monkeypatch.setattr(api, "_MegaRuntime", FakeRuntime)
    return dict(
        group=backend.buffer.group,
        num_experts=world * home,
        num_max_tokens_per_rank=16,
        num_topk=2,
        hidden=hidden,
        intermediate_hidden=ffn,
        mma_type="fp8xfp8",
        need_grad=True,
        flexbal=True,
        flexbal_proportional=True,
        max_recv_tokens=64,
    )


def test_symm_buffer_async_grad_reduce_validation_and_banks(backend, monkeypatch):
    events = []
    stream_state = {}
    _make_fake_torch(monkeypatch, events, stream_state)
    kwargs = _patch_flexbal_symm_buffer(backend, monkeypatch)

    with pytest.raises(ValueError, match="requires FlexBal without flexbal_owner_push"):
        api.SymmBuffer(
            **dict(kwargs, flexbal=False, flexbal_proportional=False, max_recv_tokens=None, ranks_per_node=4),
            async_grad_reduce=True,
        )
    with pytest.raises(ValueError, match="requires FlexBal without flexbal_owner_push"):
        api.SymmBuffer(**kwargs, flexbal_owner_push=True, async_grad_reduce=True)
    with pytest.raises(ValueError, match="async_grad_reduce_banks"):
        api.SymmBuffer(**kwargs, async_grad_reduce=True, async_grad_reduce_banks=3)
    with pytest.raises(ValueError, match="async_grad_reduce_blocks"):
        api.SymmBuffer(**kwargs, async_grad_reduce=True, async_grad_reduce_blocks=0)

    buf = api.SymmBuffer(**kwargs, async_grad_reduce=True, async_grad_reduce_banks=2, async_grad_reduce_blocks=12)
    try:
        assert buf.async_grad_reduce is True
        assert buf.rank == 1
        assert isinstance(buf.grad_reduce_scheduler, AsyncGradReduceScheduler)
        assert buf.grad_reduce_scheduler.num_banks == 2
        assert buf.grad_reduce_scheduler.blocks == 12
        backend.ext.bf16_balance_buffer_size.assert_called_with(4, 1024, 256, 2, 2, grad_banks=2)
        assert backend.ext.BalancePlan.call_args.kwargs == {"grad_banks": 2}
    finally:
        buf.destroy()


def test_scheduler_ping_pong_stream_order_and_record_stream(backend, monkeypatch):
    events = []
    stream_state = {}
    fake_torch, _, main_stream = _make_fake_torch(monkeypatch, events, stream_state)
    kwargs = _patch_flexbal_symm_buffer(backend, monkeypatch, world=4, home=2, hidden=1024, ffn=256)
    buf = api.SymmBuffer(**kwargs, async_grad_reduce=True, async_grad_reduce_banks=2, async_grad_reduce_blocks=8)
    try:
        sched = buf.grad_reduce_scheduler
        calls = []

        def fake_grad_reduce(*args):
            calls.append((stream_state["current"].name, args))

        backend.ext.grad_reduce_targets.side_effect = fake_grad_reduce

        # Note: make Tensor expose data_ptr & element_size & numel for target_ptrs construction.
        def attach_tensor_meta(t):
            t.data_ptr = lambda: t.untyped_storage().data_ptr() + t.data.ctypes.data * 0
            t.element_size = lambda: t.data.itemsize
            t.numel = lambda: int(t.data.size)
            return t

        bmap = attach_tensor_meta(Tensor(np.array([
            [0, 1, 2, -1],
            [2, 3, -1, 0],
            [4, 5, 1, -1],
            [6, 7, -1, -1],
        ], dtype=np.int32), "int32"))
        dw1 = attach_tensor_meta(fake_torch.zeros((2, 128, 64), "float32", "npu:0"))
        dw2 = attach_tensor_meta(fake_torch.zeros((2, 64, 64), "float32", "npu:0"))

        # Patch _get_target_ptrs helper attributes on created tensors via monkeypatch on Tensor class
        monkeypatch.setattr(Tensor, "data_ptr", lambda self: int(self.data.ctypes.data), raising=False)
        monkeypatch.setattr(Tensor, "element_size", lambda self: int(self.data.itemsize), raising=False)
        monkeypatch.setattr(Tensor, "numel", lambda self: int(self.data.size), raising=False)
        monkeypatch.setattr(Tensor, "to", lambda self, dtype: Tensor(self.data, dtype, self.device), raising=False)

        b0 = sched.acquire_bank(main_stream)
        assert b0 == 0
        e0 = sched.submit(main_stream, b0, bmap, dw1, dw2, 0x8000000, 0x10000, 0x90000)

        b1 = sched.acquire_bank(main_stream)
        assert b1 == 1
        e1 = sched.submit(main_stream, b1, bmap, dw1, dw2, 0x8000000, 0x110000, 0x190000)

        # Third acquire wraps to bank 0 and MUST wait on e0 on main_stream.
        b2 = sched.acquire_bank(main_stream)
        assert b2 == 0
        assert ("wait_event", "main", e0.id) in events

        assert len(calls) == 4
        assert all(stream_name == sched.reduce_stream.name for stream_name, _ in calls)
        # experts_to_copy must be contiguous [4, 2]
        assert calls[0][1][3].is_contiguous()
        assert calls[0][1][3].shape == (4, 2)
        assert calls[0][1][1:3] == (0x8000000, 0x10000)
        assert calls[1][1][1:3] == (0x8000000, 0x90000)
        assert calls[2][1][1:3] == (0x8000000, 0x110000)
        assert calls[3][1][1:3] == (0x8000000, 0x190000)
        assert sched.reduce_stream in dw1.streams
        assert sched.reduce_stream in dw2.streams

        sched.wait_all(main_stream)
        assert ("wait_event", "main", e0.id) in events
        assert ("wait_event", "main", e1.id) in events
    finally:
        buf.destroy()


def test_multilayer_ping_pong_cpu_reference_equivalence():
    """Simulate 8 layers x 32 steps Ping-Pong MoonEP reduction and verify bitwise equality and zeroing."""
    rng = np.random.default_rng(20261215)
    world, home, replicas = 4, 2, 2
    h, f = 16, 8
    num_layers, num_steps, num_banks = 8, 32, 2

    # Two shared Ping-Pong SHMEM banks across all ranks
    banks = [
        {
            "w1": np.zeros((world, replicas, 2 * f, h), dtype=np.float32),
            "w2": np.zeros((world, replicas, h, f), dtype=np.float32),
        }
        for _ in range(num_banks)
    ]
    # Per-layer main_grad accumulated over 32 steps
    async_main_w1 = [np.zeros((world, home, 2 * f, h), dtype=np.float32) for _ in range(num_layers)]
    async_main_w2 = [np.zeros((world, home, h, f), dtype=np.float32) for _ in range(num_layers)]
    serial_main_w1 = [np.zeros((world, home, 2 * f, h), dtype=np.float32) for _ in range(num_layers)]
    serial_main_w2 = [np.zeros((world, home, h, f), dtype=np.float32) for _ in range(num_layers)]

    def cpu_grad_reduce_targets(target_w, bank_buf, experts_to_copy):
        for r in range(world):
            for local_e in range(home):
                global_e = r * home + local_e
                for src_r in range(world):
                    for slot in range(replicas):
                        if experts_to_copy[src_r, slot] == global_e:
                            target_w[r, local_e] += bank_buf[src_r, slot]
        for r in range(world):
            for slot in range(replicas):
                if experts_to_copy[r, slot] >= 0:
                    bank_buf[r, slot].fill(0.0)

    # Pre-seed idle/unused slots with a sentinel to confirm ClearLocalSlots never touches them.
    sentinel = np.float32(123.456)
    next_bank = 0
    in_flight = []
    bank_owner = [None, None]

    for _step in range(num_steps):
        for layer in range(num_layers):
            # Build random placement mapping [world, home + replicas]
            mapping = np.full((world, home + replicas), -1, dtype=np.int32)
            for r in range(world):
                mapping[r, :home] = np.arange(r * home, (r + 1) * home, dtype=np.int32)
                for s in range(replicas):
                    if rng.random() < 0.65:
                        mapping[r, home + s] = int(rng.integers(0, world * home))
            experts_to_copy = np.ascontiguousarray(mapping[:, home:])

            home_dw1 = rng.standard_normal((world, home, 2 * f, h)).astype(np.float32)
            home_dw2 = rng.standard_normal((world, home, h, f)).astype(np.float32)
            rep_dw1 = rng.standard_normal((world, replicas, 2 * f, h)).astype(np.float32)
            rep_dw2 = rng.standard_normal((world, replicas, h, f)).astype(np.float32)

            # Serial reference (same rb order FP32 accumulation)
            serial_main_w1[layer] += home_dw1
            serial_main_w2[layer] += home_dw2
            for r in range(world):
                for local_e in range(home):
                    g = r * home + local_e
                    for src_r in range(world):
                        for s in range(replicas):
                            if experts_to_copy[src_r, s] == g:
                                serial_main_w1[layer][r, local_e] += rep_dw1[src_r, s]
                                serial_main_w2[layer][r, local_e] += rep_dw2[src_r, s]

            # Acquire bank (wait for previous async work on that bank if any)
            bank_id = next_bank
            next_bank = (next_bank + 1) % num_banks
            if bank_owner[bank_id] is not None:
                l_prev, map_prev = bank_owner[bank_id]
                cpu_grad_reduce_targets(async_main_w1[l_prev], banks[bank_id]["w1"], map_prev)
                cpu_grad_reduce_targets(async_main_w2[l_prev], banks[bank_id]["w2"], map_prev)
                bank_owner[bank_id] = None

            # Mark idle slots with sentinel before backward writes active slots
            for r in range(world):
                for s in range(replicas):
                    if experts_to_copy[r, s] < 0:
                        banks[bank_id]["w1"][r, s].fill(sentinel)
                        banks[bank_id]["w2"][r, s].fill(sentinel)
                    else:
                        banks[bank_id]["w1"][r, s] = rep_dw1[r, s]
                        banks[bank_id]["w2"][r, s] = rep_dw2[r, s]
            async_main_w1[layer] += home_dw1
            async_main_w2[layer] += home_dw2
            bank_owner[bank_id] = (layer, experts_to_copy)
            in_flight.append((bank_id, layer, experts_to_copy))

        # wait_all() at end of step
        for bid in range(num_banks):
            if bank_owner[bid] is not None:
                l_prev, map_prev = bank_owner[bid]
                cpu_grad_reduce_targets(async_main_w1[l_prev], banks[bid]["w1"], map_prev)
                cpu_grad_reduce_targets(async_main_w2[l_prev], banks[bid]["w2"], map_prev)
                for r in range(world):
                    for s in range(replicas):
                        if map_prev[r, s] >= 0:
                            assert np.all(banks[bid]["w1"][r, s] == 0.0)
                            assert np.all(banks[bid]["w2"][r, s] == 0.0)
                        else:
                            assert np.all(banks[bid]["w1"][r, s] == sentinel)
                            assert np.all(banks[bid]["w2"][r, s] == sentinel)
                bank_owner[bid] = None
        in_flight.clear()

    for layer in range(num_layers):
        assert np.array_equal(async_main_w1[layer], serial_main_w1[layer])
        assert np.array_equal(async_main_w2[layer], serial_main_w2[layer])


def test_udma_workspace_allocation_and_env_toggle(backend, monkeypatch):
    events = []
    stream_state = {}
    _make_fake_torch(monkeypatch, events, stream_state)
    monkeypatch.setattr(Tensor, "data_ptr", lambda self: int(self.data.ctypes.data), raising=False)
    monkeypatch.setattr(Tensor, "element_size", lambda self: int(self.data.itemsize), raising=False)
    monkeypatch.setattr(Tensor, "numel", lambda self: int(self.data.size), raising=False)
    monkeypatch.setenv("ASCEND_MOONEP_GRAD_REDUCE_USE_UDMA", "1")
    kwargs = _patch_flexbal_symm_buffer(backend, monkeypatch, world=4, home=2)
    buf = api.SymmBuffer(**kwargs, async_grad_reduce=True, async_grad_reduce_blocks=16)
    try:
        sched = buf.grad_reduce_scheduler
        assert sched.use_udma is True
        ws = sched._ensure_udma_workspace(ranks=4, slots=2)
        assert ws.shape == (512 * 1024 * 32,)
        assert ws.dtype == "float32"
        # Ping-pong UDMA workspace stays O(blocks * 2) even when ranks * slots >> blocks * 2.
        ws_large = sched._ensure_udma_workspace(ranks=32, slots=8)
        assert ws_large.shape == (512 * 1024 * 32,)
        # Too-small custom workspace must be rejected
        too_small = Tensor(np.zeros((1024,), dtype=np.float32), "float32")
        bad_sched = AsyncGradReduceScheduler(buf, use_udma=True, udma_workspace=too_small)
        with pytest.raises(ValueError, match="udma_workspace"):
            bad_sched._ensure_udma_workspace(ranks=4, slots=2)
    finally:
        buf.destroy()


@pytest.mark.parametrize("with_destinations", [True, False])
def test_w8a8_flexbal_backward_defers_and_submits(backend, monkeypatch, with_destinations):
    events = []
    stream_state = {}
    fake_torch, _, main_stream = _make_fake_torch(monkeypatch, events, stream_state)
    fake_torch.autograd.Function = object
    fake_torch.autograd.function = SimpleNamespace(once_differentiable=lambda fn: fn)
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float32 = "float32"

    # Import _w8a8_flexbal using fake torch
    sys.modules.pop("deep_ep_experimental.megamoe._w8a8", None)
    sys.modules.pop("deep_ep_experimental.megamoe._w8a8_flexbal", None)
    from deep_ep_experimental.megamoe import _w8a8_flexbal as flexbal_mod

    kwargs = _patch_flexbal_symm_buffer(backend, monkeypatch, world=4, home=2, hidden=1024, ffn=256)
    buf = api.SymmBuffer(**kwargs, async_grad_reduce=True, async_grad_reduce_banks=2, async_grad_reduce_blocks=16)
    try:
        monkeypatch.setattr(Tensor, "data_ptr", lambda self: int(self.data.ctypes.data), raising=False)
        monkeypatch.setattr(Tensor, "element_size", lambda self: int(self.data.itemsize), raising=False)
        monkeypatch.setattr(Tensor, "numel", lambda self: int(self.data.size), raising=False)
        monkeypatch.setattr(Tensor, "to", lambda self, dtype: Tensor(self.data, dtype, self.device), raising=False)

        dw1_tensor = fake_torch.zeros((2, 512, 1024), "float32", "npu:0")
        dw2_tensor = fake_torch.zeros((2, 1024, 256), "float32", "npu:0")
        dx_tensor = fake_torch.zeros((4, 1024), "bfloat16", "npu:0")
        dp_tensor = fake_torch.zeros((4, 2), "float32", "npu:0")

        plan_mock = Mock()
        plan_mock.backward = Mock(return_value=(dx_tensor, dp_tensor, dw1_tensor, dw2_tensor, None))
        buf._w8a8_backward_plan = plan_mock

        mapping = Tensor(np.array([
            [0, 1, 2, -1],
            [2, 3, -1, 0],
            [4, 5, 1, -1],
            [6, 7, -1, -1],
        ], dtype=np.int32), "int32")
        placement = SimpleNamespace(uses_physical=True, mapping=mapping)

        q_fake = Tensor(np.zeros((2, 1), dtype=np.uint8), "float8_e4m3fn")
        monkeypatch.setattr(
            flexbal_mod,
            "_execution_weights",
            lambda *a, **kw: ((q_fake, q_fake), (q_fake, q_fake), (object(), q_fake)),
        )
        buf._runtime.use_caller_stream = lambda: main_stream
        allocs = Mock()

        destinations = (dw1_tensor, dw2_tensor) if with_destinations else ()
        ctx = SimpleNamespace(
            saved_tensors=(
                None,
                None,
                Tensor(np.zeros((4, 1024), dtype=np.float32), "bfloat16"),
                None,
                None,
                None,
                Tensor(np.zeros((64, 4), dtype=np.int32), "int32"),
                Tensor(np.zeros((5,), dtype=np.int32), "int32"),
                None,
                None,
                None,
                None,
                q_fake,
                q_fake,
                q_fake,
                q_fake,
                Tensor(np.zeros((8, 256), dtype=np.uint8), "float8_e4m3fn"),
            ),
            shared_dgrad_ready=None,
            has_shared_w1=False,
            owner=buf,
            capture=None,
            placement=placement,
            weight_grad_out=destinations,
            legacy_weights=False,
            weight_grad_dtype="float32",
            shared_mx=False,
            shared_backward=None,
            source_replay=True,
            rebuild_dispatch=None,
            dispatch_bf16=False,
            recompute=False,
            p_dtype="float32",
            limit=0.0,
            allocations=allocs,
            backward_weights_provider=None,
            has_prepared_shared=False,
            saved_weight_slot=None,
        )

        dy = Tensor(np.zeros((4, 1024), dtype=np.float32), "bfloat16")
        res = flexbal_mod.W8A8Function.backward(ctx, dy)
        assert len(res) == 17
        assert plan_mock.backward.call_args.kwargs["defer_owner_reduction"] is True
        assert plan_mock.backward.call_args.kwargs["grad_bank_id"] == 0
        assert backend.ext.grad_reduce_targets.call_count == 2
        done_evt = buf.last_grad_reduce_event
        assert done_evt is not None
        if with_destinations:
            # Returns None for w1/w2 grads and does NOT wait on main_stream
            assert res[5] is None and res[6] is None
            assert ("wait_event", "main", done_evt.id) not in events
        else:
            # Without weight_grad_out, main_stream MUST wait on done_evt before returning dw1/dw2
            assert res[5] is dw1_tensor and res[6] is dw2_tensor
            assert ("wait_event", "main", done_evt.id) in events
    finally:
        buf.destroy()


def test_integrated_slot_reuse_auto_max_recv_and_async_grad_reduce(backend, monkeypatch):
    events = []
    stream_state = {}
    fake_torch, _, main_stream = _make_fake_torch(monkeypatch, events, stream_state)
    fake_torch.autograd.Function = object
    fake_torch.autograd.function = SimpleNamespace(once_differentiable=lambda fn: fn)
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float32 = "float32"
    fake_torch.float8_e4m3fn = "float8_e4m3fn"
    fake_torch.float8_e8m0fnu = "float8_e8m0fnu"

    sys.modules.pop("deep_ep_experimental.megamoe._w8a8", None)
    sys.modules.pop("deep_ep_experimental.megamoe._w8a8_flexbal", None)
    from deep_ep_experimental.megamoe import _w8a8 as w8a8_mod
    from deep_ep_experimental.megamoe import _w8a8_flexbal as flexbal_mod

    kwargs = _patch_flexbal_symm_buffer(backend, monkeypatch, world=4, home=2, hidden=1024, ffn=256)
    kwargs.pop("max_recv_tokens", None)
    buf = api.SymmBuffer(
        **kwargs,
        max_recv_tokens=None,
        symmetric_weight_layers=1,
        async_grad_reduce=True,
        async_grad_reduce_banks=2,
        async_grad_reduce_blocks=16,
    )
    try:
        # Auto-derived max_recv_tokens + 1 symmetric slot + 2 grad banks
        assert buf.max_recv_tokens == api._default_flexbal_max_recv_tokens(
            kwargs["num_max_tokens_per_rank"], kwargs["num_topk"], 4, 2
        )
        assert buf._symmetric_weight_layers == 1
        assert len(buf._symmetric_weight_slot_epochs) == 1
        assert buf.grad_reduce_scheduler.num_banks == 2

        monkeypatch.setattr(Tensor, "data_ptr", lambda self: int(self.data.ctypes.data), raising=False)
        monkeypatch.setattr(Tensor, "element_size", lambda self: int(self.data.itemsize), raising=False)
        monkeypatch.setattr(Tensor, "numel", lambda self: int(self.data.size), raising=False)
        monkeypatch.setattr(Tensor, "to", lambda self, dtype: Tensor(self.data, dtype, self.device), raising=False)
        monkeypatch.setattr(Tensor, "is_contiguous", lambda self: True, raising=False)

        dw1_tensor = fake_torch.zeros((2, 512, 1024), "float32", "npu:0")
        dw2_tensor = fake_torch.zeros((2, 1024, 256), "float32", "npu:0")
        dx_tensor = fake_torch.zeros((4, 1024), "bfloat16", "npu:0")
        dp_tensor = fake_torch.zeros((4, 2), "float32", "npu:0")
        plan_mock = Mock()
        plan_mock.backward = Mock(return_value=(dx_tensor, dp_tensor, dw1_tensor, dw2_tensor, None))
        buf._w8a8_backward_plan = plan_mock

        mapping = Tensor(np.array([
            [0, 1, 2, -1],
            [2, 3, -1, 0],
            [4, 5, 1, -1],
            [6, 7, -1, -1],
        ], dtype=np.int32), "int32")
        placement = SimpleNamespace(uses_physical=True, mapping=mapping)
        buf._runtime.use_caller_stream = lambda: main_stream
        monkeypatch.setattr(
            flexbal_mod,
            "_execution_weights",
            lambda *a, **kw: (a[1], a[2], (object(), a[1][0])),
        )
        staged_tensors = set()
        _, sym_base, _ = buf._symmetric_weight_range

        def fake_sym_addresses(planes):
            if planes and all(id(p) in staged_tensors for p in planes):
                addrs = []
                offset = 0
                for p in planes:
                    addrs.append(sym_base + offset)
                    offset += max(p.nbytes, 64)
                return tuple(addrs)
            return ()

        monkeypatch.setattr(buf, "_symmetric_weight_addresses", fake_sym_addresses)
        monkeypatch.setattr(Tensor, "nbytes", property(lambda self: int(self.data.nbytes)), raising=False)

        def make_dgrad_pair():
            w1_q = Tensor(np.zeros((2, 1024, 512), dtype=np.uint8), "float8_e4m3fn", "npu:0")
            w1_s = Tensor(np.zeros((2, 1024, 8, 2), dtype=np.uint8), "float8_e8m0fnu", "npu:0")
            w2_q = Tensor(np.zeros((2, 256, 1024), dtype=np.uint8), "float8_e4m3fn", "npu:0")
            w2_s = Tensor(np.zeros((2, 256, 16, 2), dtype=np.uint8), "float8_e8m0fnu", "npu:0")
            return (
                w8a8_mod.PreparedW8A8Weight(None, (w1_q, w1_s), main_stream, object()),
                w8a8_mod.PreparedW8A8Weight(None, (w2_q, w2_s), main_stream, object()),
            )

        staged_calls = []

        def fake_stage(prepared, *, slot, need_forward, need_dgrad, caller_stream):
            staged_calls.append((slot, need_forward, need_dgrad))
            epoch = buf._bump_symmetric_slot_epoch(slot)
            out = []
            for w in prepared:
                for t in w.dgrad_pair:
                    staged_tensors.add(id(t))
                out.append(w8a8_mod._RegisteredW8A8Weight(w.forward_pair, w.dgrad_pair, caller_stream, object(), sym_slot=slot, sym_epoch=epoch))
            return tuple(out)

        monkeypatch.setattr(buf, "_stage_symmetric_weights", fake_stage)
        call_order = []
        orig_mark = buf._mark_symmetric_slot_used

        def tracked_mark(slot, stream):
            call_order.append(("mark_slot_used", slot))
            return orig_mark(slot, stream)

        monkeypatch.setattr(buf, "_mark_symmetric_slot_used", tracked_mark)
        orig_submit = buf.grad_reduce_scheduler.submit

        def tracked_submit(*a, **kw):
            call_order.append(("submit_grad_reduce", a[1]))
            return orig_submit(*a, **kw)

        monkeypatch.setattr(buf.grad_reduce_scheduler, "submit", tracked_submit)
        provider_calls = []

        def provider():
            provider_calls.append(len(provider_calls))
            return make_dgrad_pair(), None

        observed_banks = []
        done_events = []
        for step in range(2):
            ctx = SimpleNamespace(
                saved_tensors=(
                    None,
                    None,
                    Tensor(np.zeros((4, 1024), dtype=np.float32), "bfloat16"),
                    None,
                    None,
                    None,
                    Tensor(np.zeros((64, 4), dtype=np.int32), "int32"),
                    Tensor(np.zeros((5,), dtype=np.int32), "int32"),
                    None,
                    None,
                    None,
                    None,
                    Tensor(np.zeros((8, 256), dtype=np.uint8), "float8_e4m3fn"),
                ),
                shared_dgrad_ready=None,
                has_shared_w1=False,
                owner=buf,
                capture=None,
                placement=placement,
                weight_grad_out=(dw1_tensor, dw2_tensor),
                legacy_weights=False,
                weight_grad_dtype="float32",
                shared_mx=False,
                shared_backward=None,
                source_replay=True,
                rebuild_dispatch=None,
                dispatch_bf16=False,
                recompute=False,
                p_dtype="float32",
                limit=0.0,
                allocations=Mock(),
                backward_weights_provider=provider,
                has_prepared_shared=False,
            )
            dy = Tensor(np.zeros((4, 1024), dtype=np.float32), "bfloat16")
            res = flexbal_mod.W8A8Function.backward(ctx, dy)
            assert len(res) == 17 and res[5] is None and res[6] is None
            assert plan_mock.backward.call_args.kwargs["defer_owner_reduction"] is True
            observed_banks.append(plan_mock.backward.call_args.kwargs["grad_bank_id"])
            done_events.append(buf.last_grad_reduce_event)

        assert observed_banks == [0, 1]
        assert staged_calls == [(0, False, True), (0, False, True)]
        assert provider_calls == [0, 1]
        assert call_order == [
            ("mark_slot_used", 0),
            ("submit_grad_reduce", 0),
            ("mark_slot_used", 0),
            ("submit_grad_reduce", 1),
        ]
        assert backend.ext.grad_reduce_targets.call_count == 4
        assert all(evt is not None for evt in done_events)
        # Step 1 drained step 0's in-flight grad_reduce before entering the next SHMEM collective.
        assert ("wait_event", "main", done_events[0].id) in events

        events.clear()
        buf.wait_grad_reduce(main_stream)
        assert ("wait_event", "main", done_events[1].id) in events
    finally:
        buf.destroy()
