"""Single-call training kernel profiles. A sample owns its forward state and matching backward."""

import argparse
from contextlib import contextmanager
import json
import math
import os
import time


DEFAULT_KERNEL_GAP_MS = 2.0


def _gap_ms(value):
    gap = float(value)
    if not math.isfinite(gap) or gap < 0:
        raise argparse.ArgumentTypeError("expected a finite, nonnegative gap in milliseconds")
    return gap


def add_kernel_gap_argument(parser, *, default=DEFAULT_KERNEL_GAP_MS):
    parser.add_argument(
        "--kernel-gap-ms", type=_gap_ms, default=default,
        help="Sleep before each forward and backward kernel rendezvous, including warmup and Timer "
             f"(default {DEFAULT_KERNEL_GAP_MS:g} ms, 0 disables sleep)",
    )


def parse_training_args(parser, argv=None):
    parser.add_argument(
        "--kernel-benchmark", choices=("host", "device"),
        help="Measure individual training kernels after host rendezvous; device adds a barrier on the launch stream",
    )
    add_kernel_gap_argument(parser, default=None)
    args = parser.parse_args(argv)
    if args.kernel_benchmark:
        if args.kernel_gap_ms is None:
            args.kernel_gap_ms = DEFAULT_KERNEL_GAP_MS
    elif args.kernel_gap_ms is not None:
        parser.error("--kernel-gap-ms requires --kernel-benchmark host or device")
    return args


@contextmanager
def device_entry(mode):
    """An explicit benchmark mode scopes alignment across the autograd workers."""
    if mode is None:
        yield
        return
    key = "DEEPEP_MEGAMOE_LAUNCH_BARRIER"
    previous = os.environ.get(key)
    os.environ[key] = "1" if mode == "device" else "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def finish_previous(group, gap_ms=DEFAULT_KERNEL_GAP_MS):
    import torch
    import torch.distributed as dist

    torch.npu.synchronize()
    # Wait on each rank before the rendezvous to keep host wake-up skew out of the launch.
    if gap_ms > 0:
        time.sleep(gap_ms / 1000)
    dist.barrier(group=group)


def extract_intervals(trace, names, warmup, loops, mode):
    events = trace if isinstance(trace, list) else trace["traceEvents"]
    kernels = sorted(
        (e for e in events if e.get("ph") == "X" and e.get("args", {}).get("Task Type", "").startswith("KERNEL")),
        key=lambda e: float(e["ts"]),
    )
    measured = {}
    for scope, name in names.items():
        rows = [e for e in kernels if name in e.get("name", "")]
        if len(rows) != warmup + loops:
            raise ValueError(f"{scope}: expected {warmup + loops} kernels, found {len(rows)}")
        measured[scope] = [[float(e["ts"]), float(e["dur"])] for e in rows[warmup:]]
    if mode == "device":
        barriers = [e for e in kernels if "barrier_on_stream_kernel" in e.get("name", "")]
        if len(barriers) != 2 * (warmup + loops):
            raise ValueError(f"Expected one device barrier per launch, found {len(barriers)}")
        for index, scope in enumerate(("forward", "backward")):
            gates = barriers[2 * warmup + index :: 2]
            gaps = [start - (float(gate["ts"]) + float(gate["dur"]))
                    for (start, _), gate in zip(measured[scope], gates, strict=True)]
            if any(gap < -1 for gap in gaps):
                raise ValueError(f"{scope}: barrier and kernel intervals out of order")
            measured[scope + "_barrier_gap_us"] = gaps
    return measured


def profile_calls(forward, backward, names, args, path, group):
    import torch
    from torch_npu import profiler

    mode = args.kernel_benchmark
    gap_ms = getattr(args, "kernel_gap_ms", DEFAULT_KERNEL_GAP_MS)
    activities = [profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU]
    with device_entry(mode), profiler.profile(activities=activities) as prof:
        for _ in range(args.warmup + args.loops):
            finish_previous(group, gap_ms)
            output = forward()
            finish_previous(group, gap_ms)
            backward(output)
            del output
        torch.npu.synchronize()
    prof.export_chrome_trace(str(path))
    intervals = extract_intervals(json.loads(path.read_bytes()), names, args.warmup, args.loops, mode)
    path.with_suffix(".intervals.json").write_text(json.dumps(intervals))
    return {scope: [duration / 1000 for _, duration in intervals[scope]] for scope in names}
