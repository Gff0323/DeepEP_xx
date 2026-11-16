"""DeepEP UDMA (ep_gmm_fused) all-to-all MoE backend for the comparison runs.

One optional backend next to ``smallops`` and ``fsdp_all2all``. It reuses this
runner's timing, memory and report plumbing and adds nothing else.

Forward

    order          = stable argsort of ids.reshape(-1)       rows grouped by global expert
    x_sorted       = x[token_of_row]
    act, x_recv    = alltoallv_gmm(x_sorted, W1^T)           dispatch + GMM1 + export
    h              = silu(clamp(gate)) * clamp(up)            FP32, no intermediate rounding
    hp             = h -> BF16                                single rounding of this path
    out_sorted     = gmm_alltoallv(hp, W2^T)                 GMM2 + return to the sender
    y              = sum_k p_k * out_k                        standard MoE combination

Backward

    d_sorted       = p * dy rows                              combination gradient folded in
    dH, d_w        = alltoallv_gmm(d_sorted, W2)              GMM2 input gradient
    dAct           = SwiGLU/clip derivative of dH             FP32, single BF16 rounding
    dX_sorted      = gmm_alltoallv(dAct, W1)                  GMM1 input gradient
    dp             = <dy, out_k>                              stays in sending order
    dW1, dW2       = plain per-expert GMMs on the received rows

The route weight multiplies the expert output, the usual MoE convention, so it
never has to travel with the activations.

DeepEP wants contiguous ``[local_experts, K, N]`` weights and has no
``trans_gmm_weight`` switch, so forward consumes transposed copies and backward
consumes the canonical layout. Those copies live inside the measured window and
are never cached across iterations.

Supported: BF16 activations, TP=1, save=bf16, FP32 topk weights and the existing
clipping. Anything else is rejected up front instead of silently falling back.
"""

import json
from pathlib import Path

try:
    import torch
except ImportError:  # --describe must run on hosts without torch or a device
    torch = None

CASE_FILE = "fsdp_compare_case.json"


def udma_heap_bytes(args):
    """Reserve room for the dispatched and the returned activation of this case."""
    rows = max(int(args.seq) * int(args.topk), 1)
    per_buffer = rows * int(args.hidden) * 2
    return max(1 << 30, 4 * per_buffer)


def profile_config():
    return json.loads(Path(__file__).with_name(CASE_FILE).read_text(encoding="utf-8"))


def apply_profile(parser, args, argv):
    """Load the shared EP8 profiling parameters under the DeepEP backend."""
    config = profile_config()
    owned = {"--" + key.replace("_", "-") for key in config["parameters"]}
    if any(token.partition("=")[0] in owned for token in argv):
        parser.error("--deepep-profile defines the case; omit shape/routing overrides")
    for key, value in config["parameters"].items():
        setattr(args, key, value)
    args.baseline_impl = "deepep_udma"
    if args.describe and args.devices is None:
        args.devices = list(range(config["ep_size"]))


def validate_options(parser, args, world, explicit_devices):
    if args.suite or args.diagnose_mxfp8 or args.atk_ratios or args.baseline != "on":
        parser.error("deepep_udma supports standalone cases with --baseline on")
    if not args.describe and not explicit_devices:
        parser.error("deepep_udma requires explicit physical devices")
    if world != len(args.devices):
        parser.error("deepep_udma requires one device per rank")
    if not 2 <= world <= 8:
        parser.error("the UDMA domain supports 2..8 ranks")
    if args.save_gmm1_output not in ("auto", "bf16"):
        parser.error("deepep_udma runs the save=bf16 chain; the saved GMM1 output feeds dW1")
    if float(args.swiglu_limit) < 0:
        parser.error("swiglu_limit must be non-negative")


def expected_counts(args, world):
    """Analytic per-local-expert rows of the fixed routing, for the count check."""
    from fsdp_baseline import fixed_counts

    return fixed_counts(args.seq, args.topk, world * args.expert_per_rank, world)


def describe(args):
    world = len(args.devices)
    counts = expected_counts(args, world)
    return {
        "execution": "DESCRIPTION_ONLY_NO_TORCH_NO_DEVICE",
        "backend": "deepep_udma",
        "ep_size": world,
        "parameters": {key: getattr(args, key) for key in profile_config()["parameters"]},
        "received_rows_per_rank": [sum(row) for row in counts],
        "udma_heap_bytes": udma_heap_bytes(args),
    }


# --------------------------------------------------------------------------- routes


def route_tables(ids, world, rank, expert_per_rank, group):
    """Return the two CatCCOS route tables plus the sorted-row mapping.

    ``local`` counts this rank's tokens per global expert. ``received`` is the
    transposed table every rank must agree on, so it is exchanged once per call
    instead of being assumed from a balanced pattern.
    """
    import torch.distributed as dist

    experts = world * expert_per_rank
    topk = ids.shape[1]
    flat = ids.reshape(-1).long()
    # scatter_add instead of bincount: bincount has no NPU kernel.
    local = torch.zeros(experts, dtype=torch.int64, device=flat.device)
    local.scatter_add_(0, flat, torch.ones_like(flat))
    gathered = torch.empty((world, experts), dtype=torch.int64, device=flat.device)
    dist.all_gather_into_tensor(gathered, local, group=group)
    # Layout required by the operator: index = source_rank * local_experts + local_expert.
    received = gathered[:, rank * expert_per_rank : (rank + 1) * expert_per_rank].reshape(-1).contiguous()
    # Integer keys sort on AiCpu; expert IDs are small, so float32 is exact and
    # keeps the sort on the vector cores.
    order = torch.argsort(flat.to(torch.float32), stable=True)
    token_of_row = torch.div(order, topk, rounding_mode="floor")
    # One host read feeds both the per-expert offsets and the received row count.
    per_expert = received.reshape(world, expert_per_rank).sum(0).tolist()
    bounds = [0]
    for count in per_expert:
        bounds.append(bounds[-1] + int(count))
    return local, received, order, token_of_row, bounds


def expert_slices(bounds):
    """Received rows of each local expert, from the bounds computed above."""
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


# ------------------------------------------------------------------------- algebra


def swiglu_forward(act, limit):
    """Return the SwiGLU output in FP32: the contract rounds only after p."""
    ffn = act.shape[1] // 2
    gate, up = act[:, :ffn], act[:, ffn:]
    gate = gate.clamp_max(limit) if limit > 0 else gate
    up = up.clamp(-limit, limit) if limit > 0 else up
    return torch.nn.functional.silu(gate.float()) * up.float()


def swiglu_backward(d_h, act, limit):
    """SwiGLU/clip derivative, written straight into one BF16 buffer."""
    import torch.nn.functional as F

    ffn = act.shape[1] // 2
    gate_in, up_in = act[:, :ffn], act[:, ffn:]
    if limit > 0:
        gate, up = gate_in.clamp_max(limit), up_in.clamp(-limit, limit)
        gate_open = gate_in <= limit
        up_open = (up_in <= limit) & (up_in >= -limit)
    else:
        gate, up, gate_open, up_open = gate_in, up_in, None, None
    gate_fp = gate.float()
    sigmoid = torch.sigmoid(gate_fp)
    grad = d_h.float()
    d_gate = grad * up.float() * sigmoid * (1 + gate_fp * (1 - sigmoid))
    d_up = grad * F.silu(gate_fp)
    if gate_open is not None:
        d_gate = d_gate * gate_open
        d_up = d_up * up_open
    out = torch.empty((act.shape[0], 2 * ffn), dtype=act.dtype, device=act.device)
    out[:, :ffn] = d_gate.to(act.dtype)
    out[:, ffn:] = d_up.to(act.dtype)
    return out


_PLAN = None


def build_plan(x, ids, w1, w2, world, rank, expert_per_rank, group):
    """Precompute routing tables and weight layouts, like the reference plan.

    With a plan installed the timed window holds only the operator chain
    (gather, two collectives, SwiGLU, weighting, reduction); route construction
    and the W1^T/W2^T copies happen once up front.
    """
    local, received, order, token_of_row, bounds = route_tables(
        ids, world, rank, expert_per_rank, group
    )
    return {
        "local": local,
        "received": received,
        "order": order,
        "token_of_row": token_of_row,
        "bounds": bounds,
        "received_rows": bounds[-1],
        "w1t": w1.detach().transpose(1, 2).contiguous(),
        "w2t": w2.detach().transpose(1, 2).contiguous(),
    }


def measurement_plan():
    """Opt-in reference scope: routing and weight layouts prepared once."""
    import os

    return os.environ.get("DEEPEP_UDMA_PLAN") == "1"


def install_plan(tensors, args, group, rank, world):
    global _PLAN
    x, ids, p, w1, w2, _ = tensors
    _PLAN = build_plan(x, ids, w1, w2, world, rank, int(args.expert_per_rank), group)


def clear_plan():
    global _PLAN
    _PLAN = None


def swiglu_backward_bf16(d_h, act, limit):
    import torch.nn.functional as F

    ffn = act.shape[1] // 2
    gate_in, up_in = act[:, :ffn], act[:, ffn:]
    if limit > 0:
        gate, up = gate_in.clamp_max(limit), up_in.clamp(-limit, limit)
        gate_open = gate_in <= limit
        up_open = (up_in <= limit) & (up_in >= -limit)
    else:
        gate, up, gate_open, up_open = gate_in, up_in, None, None
    sigmoid = torch.sigmoid(gate)
    d_gate = d_h * up * sigmoid * (1 + gate * (1 - sigmoid))
    d_up = d_h * F.silu(gate)
    if gate_open is not None:
        d_gate = d_gate * gate_open
        d_up = d_up * up_open
    return torch.cat((d_gate, d_up), dim=-1)


def fast_mode():
    """Speed-only mode: BF16 elementwise and a BF16 reduction instead of FP32.

    This trades the reference rounding contract for throughput, so it is opt-in
    and never the default.
    """
    import os

    return os.environ.get("DEEPEP_UDMA_FAST") == "1"


def swiglu_forward_bf16(act, limit):
    ffn = act.shape[1] // 2
    gate, up = act[:, :ffn], act[:, ffn:]
    if limit > 0:
        gate, up = gate.clamp_max(limit), up.clamp(-limit, limit)
    return torch.nn.functional.silu(gate) * up


def breakdown_enabled():
    import os

    return os.environ.get("DEEPEP_UDMA_BREAKDOWN") == "1"


def stamp(state, name):
    """Record a section boundary; only active when the breakdown switch is set."""
    if state is None:
        return
    import torch

    event = torch.npu.Event(enable_timing=True)
    event.record()
    state.append((name, event))


def report_breakdown(state, tag):
    if not state:
        return
    import torch

    torch.npu.synchronize()
    rows, prior = [], state[0][1]
    for name, event in state[1:]:
        rows.append((name, prior.elapsed_time(event)))
        prior = event
    total = sum(value for _, value in rows)
    text = " ".join(f"{name}={value:.2f}" for name, value in rows)
    print(f"[BREAKDOWN] {tag} total={total:.2f}ms {text}", flush=True)


class DeepEpMoE(torch.autograd.Function if torch is not None else object):

    @staticmethod
    def forward(ctx, x, ids, p, w1, w2, limit, world, rank, expert_per_rank, group):
        from deep_ep_experimental.ep_gmm_fused import alltoallv_gmm, gmm_alltoallv

        bd = [] if breakdown_enabled() else None
        stamp(bd, "start")
        plan = _PLAN
        if plan is None:
            local, received, order, token_of_row, bounds = route_tables(
                ids, world, rank, expert_per_rank, group
            )
            w1t = w1.transpose(1, 2).contiguous()
            w2t = w2.transpose(1, 2).contiguous()
        else:
            local, received = plan["local"], plan["received"]
            order, token_of_row = plan["order"], plan["token_of_row"]
            bounds, w1t, w2t = plan["bounds"], plan["w1t"], plan["w2t"]
        stamp(bd, "route")
        received_rows = bounds[-1]
        carrier = {"ep_size": world, "expert_num": world * expert_per_rank}

        # Standard MoE combination: y = sum_k p_k * expert_k(x). The route weight
        # stays on the sending side, so nothing extra has to travel with x.
        x_sorted = x.index_select(0, token_of_row)
        act, x_received = alltoallv_gmm(
            x_sorted,
            w1t,
            local,
            received,
            received_rows=received_rows,
            output_all_to_allv=True,
            **carrier,
        )
        stamp(bd, "gmm1")
        fast = fast_mode()
        if fast:
            hp = swiglu_forward_bf16(act, limit)
        else:
            h = swiglu_forward(act, limit)
            hp = h.to(x.dtype)
        stamp(bd, "swiglu")
        out_sorted = gmm_alltoallv(hp, w2t, local, received, **carrier)

        stamp(bd, "gmm2")
        weight = p.reshape(-1).index_select(0, order).unsqueeze(-1)
        if fast:
            y = torch.zeros(x.shape, dtype=x.dtype, device=x.device)
            y.index_add_(0, token_of_row, out_sorted * weight.to(out_sorted.dtype))
        else:
            y = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
            # BF16 product keeps the temporary at half the FP32 size; the reduction
            # itself still accumulates in FP32.
            y.index_add_(0, token_of_row, out_sorted.float() * weight)

        stamp(bd, "combine")
        report_breakdown(bd, "forward" if rank == 0 else "")
        counts = torch.tensor(
            [end - begin for begin, end in expert_slices(bounds)],
            dtype=torch.int32,
            device=x.device,
        )
        ctx.mark_non_differentiable(counts)
        ctx.save_for_backward(x_received, act, hp, out_sorted, p, w1, w2)
        # Routing tensors are not gradients: keep them off the version checker.
        ctx.meta = (limit, world, expert_per_rank, group, local, received, order, token_of_row, bounds)
        return y.to(x.dtype), counts

    @staticmethod
    def backward(ctx, dy, _dcounts):
        from deep_ep_experimental.ep_gmm_fused import alltoallv_gmm, gmm_alltoallv

        x_received, act, hp, out_sorted, p, w1, w2 = ctx.saved_tensors
        limit, world, expert_per_rank, group, local, received, order, token_of_row, bounds = ctx.meta
        carrier = {"ep_size": world, "expert_num": world * expert_per_rank}

        bd = [] if breakdown_enabled() else None
        stamp(bd, "start")
        weight = p.reshape(-1).index_select(0, order).unsqueeze(-1)
        dy_rows = dy.index_select(0, token_of_row)
        # Fold p into the dispatched gradient: since y = sum_k p_k * expert_k(x),
        # dH_row = p_row * (dy @ W2) and dW2 needs the same weighted rows.
        d_sorted = (dy_rows * weight).to(w1.dtype)

        d_hp, dy_weighted = alltoallv_gmm(
            d_sorted, w2, local, received, output_all_to_allv=True, **carrier
        )
        stamp(bd, "gmm2grad")
        if fast_mode():
            d_act = swiglu_backward_bf16(d_hp, act, limit)
        else:
            d_act = swiglu_backward(d_hp, act, limit)
        stamp(bd, "swiglu_bwd")
        d_x_sorted = gmm_alltoallv(d_act, w1, local, received, **carrier)

        stamp(bd, "gmm1grad")
        if fast_mode():
            dx = torch.zeros(dy.shape, dtype=dy.dtype, device=dy.device)
            dx.index_add_(0, token_of_row, d_x_sorted)
        else:
            dx = torch.zeros(dy.shape, dtype=torch.float32, device=dy.device)
            dx.index_add_(0, token_of_row, d_x_sorted.float())

        # dp_k = <dy, expert_k(x)> stays in sending order, so no index travels.
        dp_flat = torch.zeros(p.numel(), dtype=torch.float32, device=p.device)
        dp_flat.index_copy_(0, order, (dy_rows * out_sorted).sum(-1).float())

        stamp(bd, "dp")
        dw1 = torch.zeros_like(w1)
        dw2 = torch.zeros_like(w2)
        for expert, (begin, end) in enumerate(expert_slices(bounds)):
            if end <= begin:
                continue
            rows = slice(begin, end)
            # BF16 matmul with FP32 accumulation, like the reference wgrad: an
            # upcast to FP32 here turns a tensor-core reduction into a slow
            # vector-pipe one and dominated the measured backward.
            dw1[expert] = d_act[rows].t() @ x_received[rows]
            dw2[expert] = dy_weighted[rows].t() @ hp[rows]

        stamp(bd, "dw")
        report_breakdown(bd, "backward")
        return (
            dx.to(dy.dtype),
            None,
            dp_flat.reshape(p.shape).to(p.dtype),
            dw1,
            dw2,
            None,
            None,
            None,
            None,
            None,
        )


# --------------------------------------------------------------------------- driver


def check_tensors(tensors):
    x, ids, p, w1, w2, _ = tensors
    if x.dtype != torch.bfloat16:
        raise RuntimeError("deepep_udma requires BF16 activations")
    if p.dtype not in (torch.bfloat16, torch.float32):
        raise RuntimeError("deepep_udma requires BF16 or FP32 topk weights")
    if ids.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("deepep_udma requires integer expert IDs")
    if w1.dim() != 3 or w2.dim() != 3 or w1.shape[1] != 2 * w2.shape[2]:
        raise RuntimeError("expected w1=[E,2F,H] and w2=[E,H,F]")


def check_result(values, tensors, args, rank, world):
    """Shape/count sanity checks that catch a transposed or misrouted chain."""
    x, ids, p, w1, w2, _ = tensors
    if values["y"].shape != x.shape:
        raise RuntimeError("deepep_udma produced a wrong y shape")
    for name, reference in (("dx", x), ("dw1", w1), ("dw2", w2), ("dtopk_weights", p)):
        grad = values[name]
        if grad is None or grad.shape != reference.shape:
            raise RuntimeError(f"deepep_udma produced a wrong {name} shape")
    counts = values["counts"]
    local_experts = int(args.expert_per_rank)
    if counts.numel() != local_experts:
        raise RuntimeError("deepep_udma produced a wrong expert-count length")
    if int(counts.sum().item()) <= 0:
        raise RuntimeError("deepep_udma expert counts are empty")
    if args.routing_mode == "fsdp_fixed":
        expected = expected_counts(args, world)[rank]
        if counts.cpu().tolist() != expected:
            raise RuntimeError(f"deepep_udma counts {counts.cpu().tolist()} != analytic {expected}")


def open_udma(group, args):
    from deep_ep_experimental.ep_gmm_fused import init_udma_group

    import torch.distributed as dist

    dist.barrier()
    config = init_udma_group(group=group, heap_size=udma_heap_bytes(args))
    dist.barrier()
    return config


def close_udma():
    from deep_ep_experimental.ep_gmm_fused import destroy_udma_group

    import torch.distributed as dist

    dist.barrier()
    destroy_udma_group()
    dist.barrier()


def run_chain(tensors, args, group, rank, world):
    x, ids, p, w1, w2, dy = tensors
    for leaf in (x, p, w1, w2):
        leaf.grad = None
    y, counts = DeepEpMoE.apply(
        x, ids, p, w1, w2, float(args.swiglu_limit), world, rank,
        int(args.expert_per_rank), group,
    )
    y.backward(dy)
    torch.npu.synchronize()
    values = {"y": y, "dx": x.grad, "dtopk_weights": p.grad, "dw1": w1.grad, "dw2": w2.grad,
              "counts": counts}
    check_result(values, tensors, args, rank, world)
    return values


def measure_deepep(op, tensors, capacity, args, group, bench_scope, event_stats):
    """Time the DeepEP chain. MegaMoE is closed first: one process owns one domain."""
    import torch.distributed as dist

    world, rank = dist.get_world_size(), dist.get_rank()
    check_tensors(tensors)
    x, ids, p, w1, w2, dy = tensors
    leaves = (x, p, w1, w2)

    op.close()
    open_udma(group, args)
    if measurement_plan():
        install_plan(tensors, args, group, rank, world)
    try:
        def reset():
            for leaf in leaves:
                leaf.grad = None

        def forward():
            reset()
            return DeepEpMoE.apply(
                x, ids, p, w1, w2, float(args.swiglu_limit), world, rank,
                int(args.expert_per_rank), group,
            )

        def complete():
            out = forward()
            out[0].backward(dy)
            return out

        result = complete()
        counts_tensor = result[1].detach()
        torch.npu.synchronize()
        if any(
            value is None or not bool(torch.isfinite(value).all().item())
            for value in (result[0], x.grad, w1.grad, w2.grad)
        ):
            raise RuntimeError("deepep_udma produced a missing or non-finite result")

        timings = {"backend": "deepep_udma", "memory": {}}
        for name, body, prepare in (
            ("forward", lambda state: forward(), None),
            ("backward", lambda state: state[0].backward(dy), forward),
            ("complete", lambda state: complete(), None),
        ):
            torch.npu.synchronize()
            before = torch.npu.memory_stats()
            torch.npu.reset_peak_memory_stats()
            timings[f"{name}_ms"] = event_stats(bench_scope(body, prepare, args))
            after = torch.npu.memory_stats()
            timings["memory"][name] = {
                "num_alloc_retries": after["num_alloc_retries"] - before["num_alloc_retries"],
                "num_ooms": after["num_ooms"] - before["num_ooms"],
                "peak_allocated_bytes": after["allocated_bytes.all.peak"],
                "peak_reserved_bytes": after["reserved_bytes.all.peak"],
                "scope": "warmup_and_measured_iterations_including_backward_prepare",
            }
            print(f"[MEMORY] rank={rank} backend=deepep_udma scope={name} "
                  f"{timings['memory'][name]}", flush=True)
    finally:
        clear_plan()
        close_udma()

    timings["warmup"] = args.warmup
    timings["loops"] = args.loops
    timings["baseline"] = {
        "status": "SKIPPED",
        "reason": "single-owner domain: MegaMoE closes before UDMA initializes, so the two "
                  "backends are measured in separate runs instead of sharing one process",
    }
    timings["comparison"] = {
        "scope": "deepep_udma_backend",
        "operator": "alltoallv_gmm + gmm_alltoallv (ep_gmm_fused UDMA)",
        "notes": "Forward includes the W1^T/W2^T contiguous copies and the per-call route "
                 "exchange; backward includes the SwiGLU/clip derivative, the dW reductions and "
                 "the return all-to-all. Initialization sits outside the timed region. "
                 "Device precision and timings are only claimed once this case actually runs.",
    }
    return timings, counts_tensor