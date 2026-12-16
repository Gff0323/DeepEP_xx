# Copyright (c) 2026, FlexBal contributors

"""Asynchronous MoonEP grad_reduce scheduler with Ping-Pong SHMEM banks."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _api():
    from . import api

    return api


class AsyncGradReduceScheduler:
    """Manage Ping-Pong SHMEM banks and async stream execution for MoonEP grad_reduce."""

    _MAX_PTR_CACHE_ENTRIES = 256
    _UDMA_TILE_ELEMENTS = 512 * 1024

    def __init__(
        self,
        sym_buffer,
        *,
        num_banks: int = 2,
        blocks: int = 16,
        use_udma: bool | None = None,
        udma_workspace: torch.Tensor | None = None,
    ):
        if type(num_banks) is not int or num_banks < 1:
            raise ValueError("num_banks must be a positive integer")
        if type(blocks) is not int or blocks < 1:
            raise ValueError("blocks must be a positive integer")
        if use_udma is not None and type(use_udma) is not bool:
            raise TypeError("use_udma must be bool or None")

        self.sym_buffer = sym_buffer
        self.device = sym_buffer._device
        self.num_banks = num_banks
        self.blocks = blocks
        self.use_udma = (
            os.environ.get("ASCEND_MOONEP_GRAD_REDUCE_USE_UDMA", "0") == "1"
            if use_udma is None
            else bool(use_udma)
        )
        npu = _api().npu_api()
        self.reduce_stream = npu.Stream(device=self.device)
        self._bank_free_events = [None] * num_banks
        self._in_flight_events = []
        self._next_bank = 0
        self._ptr_cache = {}
        self._udma_workspace = udma_workspace

    def _get_target_ptrs(self, grad_tensor: torch.Tensor) -> torch.Tensor:
        import torch

        if (
            grad_tensor.dtype != torch.float32
            or grad_tensor.ndim != 3
            or not grad_tensor.is_contiguous()
            or grad_tensor.device != self.device
        ):
            raise ValueError(
                "Async grad_reduce targets must be contiguous FP32 3D tensors on the buffer NPU device"
            )
        key = (grad_tensor.data_ptr(), tuple(grad_tensor.shape))
        ptrs = self._ptr_cache.get(key)
        if ptrs is None:
            if len(self._ptr_cache) >= self._MAX_PTR_CACHE_ENTRIES:
                self._ptr_cache.clear()
            home, rows, cols = grad_tensor.shape
            stride_bytes = rows * cols * grad_tensor.element_size()
            base = grad_tensor.data_ptr()
            ptrs = torch.tensor(
                [base + i * stride_bytes for i in range(home)],
                dtype=torch.int64,
                device=self.device,
            )
            self._ptr_cache[key] = ptrs
        return ptrs

    def _ensure_udma_workspace(self, ranks: int, slots: int) -> torch.Tensor | None:
        import torch

        if not self.use_udma:
            return None
        del ranks, slots
        required = self._UDMA_TILE_ELEMENTS * (self.blocks * 2)
        ws = self._udma_workspace
        if ws is not None:
            if (
                ws.dtype != torch.float32
                or ws.device != self.device
                or not ws.is_contiguous()
                or ws.numel() < required
            ):
                raise ValueError(
                    f"udma_workspace must be contiguous FP32 on {self.device} with at least {required} elements"
                )
            return ws
        self._udma_workspace = torch.empty((required,), dtype=torch.float32, device=self.device)
        return self._udma_workspace

    def acquire_bank(self, main_stream) -> int:
        """Called on main_stream BEFORE MegaMoE backward writes to SHMEM grad bank."""
        bank_id = self._next_bank
        self._next_bank = (bank_id + 1) % self.num_banks
        evt = self._bank_free_events[bank_id]
        if evt is not None:
            main_stream.wait_event(evt)
        return bank_id

    def submit(
        self,
        main_stream,
        bank_id: int,
        balance_map: torch.Tensor,
        main_grad_w1: torch.Tensor,
        main_grad_w2: torch.Tensor,
        shmem_base_addr: int,
        grad1_offset: int,
        grad2_offset: int,
    ):
        """Called on main_stream IMMEDIATELY AFTER MegaMoE backward finishes."""
        import torch

        if not 0 <= bank_id < self.num_banks:
            raise ValueError(f"bank_id={bank_id} out of range [0, {self.num_banks})")
        if balance_map.ndim != 2 or balance_map.dtype != torch.int32 or not balance_map.is_contiguous():
            raise ValueError("balance_map must be a contiguous INT32 2D tensor")

        home = main_grad_w1.shape[0]
        world = balance_map.shape[0]
        replicas = balance_map.shape[1] - home
        if replicas < 0 or main_grad_w2.shape[0] != home:
            raise ValueError("main_grad_w1, main_grad_w2 and balance_map shapes disagree")

        npu = _api().npu_api()
        # Materialize experts_to_copy, target pointer tables and optional UDMA scratch
        # on main_stream before recording ready_evt so reduce_stream observes their H2D/allocs.
        experts_to_copy = balance_map[:, home : home + replicas].contiguous()
        w1_ptrs = self._get_target_ptrs(main_grad_w1)
        w2_ptrs = self._get_target_ptrs(main_grad_w2)
        udma_workspace = self._ensure_udma_workspace(world, replicas)
        ready_evt = npu.Event()
        ready_evt.record(main_stream)

        with npu.stream(self.reduce_stream):
            self.reduce_stream.wait_event(ready_evt)
            ext = _api()._extension()
            rank = self.sym_buffer.rank
            ext.grad_reduce_targets(
                w1_ptrs,
                shmem_base_addr,
                grad1_offset,
                experts_to_copy,
                home,
                main_grad_w1.shape[1],
                main_grad_w1.shape[2],
                world,
                replicas,
                rank,
                self.blocks,
                self.use_udma,
                udma_workspace,
            )
            ext.grad_reduce_targets(
                w2_ptrs,
                shmem_base_addr,
                grad2_offset,
                experts_to_copy,
                home,
                main_grad_w2.shape[1],
                main_grad_w2.shape[2],
                world,
                replicas,
                rank,
                self.blocks,
                self.use_udma,
                udma_workspace,
            )
            experts_to_copy.record_stream(self.reduce_stream)
            w1_ptrs.record_stream(self.reduce_stream)
            w2_ptrs.record_stream(self.reduce_stream)
            main_grad_w1.record_stream(self.reduce_stream)
            main_grad_w2.record_stream(self.reduce_stream)
            if udma_workspace is not None:
                udma_workspace.record_stream(self.reduce_stream)

            done_evt = npu.Event()
            done_evt.record(self.reduce_stream)
            self._bank_free_events[bank_id] = done_evt
            self._in_flight_events.append(done_evt)
        return done_evt

    def wait_all(self, main_stream=None) -> None:
        """Called BEFORE optimizer.step() to ensure all main_grad reductions are visible."""
        if not self._in_flight_events:
            return
        npu = _api().npu_api()
        stream = main_stream or npu.current_stream(self.device)
        for evt in self._in_flight_events:
            stream.wait_event(evt)
        self._in_flight_events.clear()

    def clear(self) -> None:
        self._bank_free_events = [None] * self.num_banks
        self._in_flight_events.clear()
        self._ptr_cache.clear()
        self._udma_workspace = None
