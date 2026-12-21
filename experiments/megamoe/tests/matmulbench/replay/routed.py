"""Single-launch per-expert GMM replay. No communication, shared expert or readiness simulation."""

import hashlib
import time

from .plan import STAGES, ceil


def describe(plan, load):
    base = plan.describe()
    return dict(shape=base["shape"], local_experts=plan.experts, aic=base["aic"], shared=0,
                dw="fp32", x_pitch=plan.x_pitch, dy_pitch=plan.dy_pitch, communication=False, load=load)


def load_plan(plan, routing, rows, seed, rank):
    e = plan.experts
    if routing not in ("balanced", "random", "expert_hot"):
        raise ValueError("invalid route generation")
    if e > 128 or not 0 <= rank < plan.ep:
        raise ValueError("need <=128 local experts and a valid destination rank")
    if rows is not None:
        if routing != "balanced" or rank:
            raise ValueError("--expert-rows cannot be combined with a generated route or destination rank")
        counts = [int(s) for s in rows.split(",")]
        routing = "explicit"
    elif routing == "balanced":
        counts = [plan.rows] * e
    else:
        # Same distinct TopK sampling (including 25% slot-zero bias) as commbench.routes.make_ids.
        import numpy as np

        rng = np.random.default_rng(seed)
        counts = np.zeros(e, dtype=np.int64)
        for _ in range(plan.ep):
            ids = np.empty((plan.tokens, plan.topk), np.int32)
            ids[:, 0] = rng.integers(plan.global_experts, size=plan.tokens)
            if routing == "expert_hot":
                hot = rng.random(plan.tokens) < 0.25
                ids[hot, 0] = rng.integers(1, size=hot.sum())
            for j in range(1, plan.topk):
                due = np.arange(plan.tokens)
                while due.size:
                    ids[due, j] = rng.integers(plan.global_experts, size=due.size)
                    due = due[(ids[due, :j] == ids[due, j : j + 1]).any(axis=1)]
            counts += np.bincount(ids.ravel(), minlength=plan.global_experts)[rank * e : (rank + 1) * e]
        counts = counts.tolist()
    if len(counts) != e or min(counts) < 0 or not any(counts) or max(counts) > plan.ep * plan.tokens:
        raise ValueError("one nonnegative count per expert, at least one active, at most EP*M each")
    lengths = [ceil(count, 64) * 64 for count in counts]
    # Match InitExpertOffsetCache for internal token-axis storage with full row capacity.
    pitches = [ceil(count, 128) * 128 for count in counts] if e <= 32 else lengths
    hot = None
    if 1 < e <= 32:
        largest = max(counts)
        free_tiles = largest * (2 * plan.hidden - plan.dy_pitch) // (512 * plan.hidden)
        if largest > 2 * sum(counts) // max(e, 4) and free_tiles:
            hot = counts.index(largest)
    if max(plan.x_pitch, plan.dy_pitch, 2 * plan.ffn) * sum(pitches) >= 2**32:
        raise ValueError("routed buffers exceed 32-bit addressing")
    return dict(
        routing=routing, destination=None if routing == "explicit" else rank, rows=counts,
        active=sum(x > 0 for x in counts), valid_rows=sum(counts), dw_k=lengths,
        dw_pitch=pitches, hot_expert=hot, dw_k_tail=[x % 256 for x in lengths], padded_rows=sum(lengths),
    )


class Routed:
    """Reuse the dense independent reference for each expert, then pack the operands once."""

    def __init__(self, stage, args):
        import torch
        from .matrix import Gemm

        self.stage = stage
        self.dW = stage.startswith("dw")
        self.m, self.n, self.k, self.pitch = args.plan.matrices()[stage]
        torch.npu.manual_seed(args.seed)
        load = args.load
        metadata = load["rows"] + load["dw_pitch"] + [int(load["hot_expert"] is None)]
        self.counts = torch.tensor(metadata, dtype=torch.int32, device="npu")
        parts = [Gemm(stage, args, valid_rows=x, dw_pitch=pitch)
                 for x, pitch in zip(load["rows"], load["dw_pitch"]) if x]
        # keep = [B, scaleB, packedA] or [B, scaleB, A, scaleA]. All data/scale elements are bytes.
        self.keep = [
            torch.cat([t.view(torch.uint8).reshape(-1) for t in tensors])
            for tensors in zip(*(p.keep for p in parts), strict=True)
        ]
        w, sw, x = (t.data_ptr() for t in self.keep[:3])
        sx = x + self.k if self.pitch else self.keep[3].data_ptr()
        self.ref = torch.cat([p.ref for p in parts])
        self.out = torch.empty_like(self.ref, dtype=parts[0].dtype)
        self.ptr = (x, w, sx, sw, self.out.data_ptr(), self.counts.data_ptr())
        self.hash = hashlib.sha256(self.ref.cpu().numpy()).hexdigest()

    def check(self):
        import torch

        bad = self.out.view(torch.int32) != self.ref.view(torch.int32)
        if bad.any().item():
            raise ValueError((self.stage, "different words", bad.sum().item()))


def measure(lib, args, data, save):
    import torch

    stream = torch.npu.current_stream()
    op = data.stage
    paired = int(op == "gmm1")
    schedule = (0, 0, 1, 2, 3, 4)[STAGES.index(op)]

    def run(batch):
        status = lib.launch_routed(
            stream.npu_stream, *data.ptr, data.m, data.n // (1 + paired), data.k, paired,
            args.plan.experts, data.pitch, batch, schedule, args.load["active"],
        )
        if status:
            raise RuntimeError((op, status))

    def check():
        data.out.fill_(float("nan"))
        run(1)
        data.check()

    save(op, "before")
    check()
    samples, gaps = {}, []
    for label in (["continuous", "spaced"] if args.gap_us else ["continuous"]):
        save(op, label)
        events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
                  for _ in range(args.warmup + args.loops)]
        stream.synchronize()
        for start, end in events:
            if label == "spaced":
                before = time.perf_counter_ns()
                time.sleep(args.gap_us / 1e6)
                gaps.append((time.perf_counter_ns() - before) / 1000)
            start.record(stream)
            run(args.batch)
            end.record(stream)
            if label == "spaced":
                end.synchronize()
        events[-1][1].synchronize()
        samples[label] = [a.elapsed_time(b) / args.batch for a, b in events[args.warmup:]]
        check()
    return dict(samples_ms=samples, sleep_us=gaps, passed=True, reference={op: data.hash})
