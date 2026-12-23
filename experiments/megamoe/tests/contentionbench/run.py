"""Collect the single-device dW1 / dX controls for one explicit device."""

import argparse
import ctypes as C
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

if __package__:
    from .report import CONFIG, MODES, check, export, summarize
else:
    from report import CONFIG, MODES, check, export, summarize


def order_for(profile, seed):
    rng = np.random.default_rng(seed)
    order = []
    for i in range(CONFIG[profile][2]):
        if profile == "memup" or i % 2 == 0:
            block = list(MODES[profile])
            rng.shuffle(block)
        if i % 2:
            block.reverse()
        order.extend(block)
    return order


@contextmanager
def events(profile, npu, stream):
    """The historical four-expert and six-expert tools used different Event APIs."""
    if profile == "memup":
        start = npu.Event(enable_timing=True)
        stop = npu.Event(enable_timing=True)

        def time_torch(op):
            start.record(stream)
            op()
            stop.record(stream)
            stream.synchronize()
            return start.elapsed_time(stop) * 1000

        yield time_torch
        return

    acl = C.CDLL("libascendcl.so")
    ptr = C.c_void_p(stream.npu_stream)
    start, stop = C.c_void_p(), C.c_void_p()

    def time_acl(op):
        check(acl.aclrtRecordEvent(start, ptr) == 0, "start")
        op()
        check(acl.aclrtRecordEvent(stop, ptr) == 0, "stop")
        check(acl.aclrtSynchronizeStream(ptr) == 0, "stream")
        ms = C.c_float()
        check(acl.aclrtEventElapsedTime(C.byref(ms), start, stop) == 0, "duration")
        return ms.value * 1000

    try:
        for event in (start, stop):
            check(acl.aclrtCreateEventWithFlag(C.byref(event), 8) == 0, "event")
        yield time_acl
    finally:
        for event in (start, stop):
            if event.value:
                acl.aclrtDestroyEvent(event)


def collect(opt):
    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(2)
    torch.npu.set_device(opt.device)
    stream = torch.npu.current_stream()
    probe = opt.build / "probe.so"
    library = C.CDLL(str(probe.resolve()))
    run = library.run_mem
    run.argtypes = [C.c_void_p] * 10 + [C.c_uint32, C.c_uint32]
    run.restype = C.c_int
    profile, dest = opt.profile, opt.out
    experts, delay, blocks = CONFIG[profile]
    check(library.expert_count() == experts, "build profile")
    dest.mkdir()
    h, k = 3584, 4096
    rng = np.random.default_rng(122151)

    def value():
        sign = rng.integers(0, 2, size=(experts, h, k), dtype="uint8") * 128
        data = sign + rng.integers(24, 65, size=sign.shape, dtype="uint8")
        return torch.from_numpy(data).to("npu")

    def scale():
        return torch.from_numpy(rng.integers(125, 129, size=(experts, h, k // 32), dtype="uint8")).to("npu")

    def bf(shape):
        return torch.from_numpy(rng.normal(0, 0.25, size=shape).astype("float32")).bfloat16()

    def sha(cpu):
        return hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()

    z, x, sz, sx = value(), value(), scale(), scale()
    dw = torch.empty((experts, h, h), device="npu", dtype=torch.float32)
    routes, shared = bf((k, 8, h)), bf((k, h))
    rt, sh = routes.to("npu"), shared.to("npu")
    dx = torch.empty_like(sh)
    params = [stream.npu_stream] + [buf.data_ptr() for buf in (z, x, sz, sx, dw, rt, sh, dx)]
    reference = routes[:, 0, :].float() + 0.0
    for col in range(1, 8):
        reference.add_(routes[:, col, :])
    reference = (reference.bfloat16().float() + shared.float()).bfloat16()
    order = order_for(profile, opt.seed)
    clocks = torch.zeros((len(order), 96, 16), dtype=torch.int64, device="npu")

    def launch(index, mode):
        ptr = clocks[index].data_ptr()
        torch.npu.synchronize()
        time.sleep(0.002)
        stream.synchronize()

        def op():
            check(run(*params, ptr, mode, delay) == 0, "launch")

        return elapsed(op)

    def verify(name):
        checks = {}
        for mode in MODES[profile]:
            dw.fill_(float("nan"))
            dx.fill_(float("nan"))
            launch(0, mode)
            weight = dw.cpu()
            check(torch.isfinite(weight).all() and weight.abs().sum() > 0, "invalid dW1")
            digest = sha(weight)
            if not mode:
                checks["ref"] = digest
            check(digest == checks["ref"], f"dW1 differs in mode {mode}")
            checks[str(mode)] = digest
            if mode & 7 == 7:
                actual = dx.cpu()
                check(
                    torch.equal(actual.view(torch.int16), reference.view(torch.int16)),
                    f"dX differs in mode {mode}",
                )
                checks["dx"] = sha(actual)
        (dest / name).write_text(json.dumps(checks), encoding="utf-8")

    with events(profile, torch.npu, stream) as elapsed:
        verify("checks.json")
        for _ in range(5):
            for mode in MODES[profile]:
                launch(0, mode)
        times = [launch(i, mode) for i, mode in enumerate(order)]
        # Snapshot before the second output check reuses the first clock slot.
        np.savez_compressed(
            dest / "meas.npz",
            modes=order,
            us=times,
            stamp=clocks.cpu().numpy(),
            delay=delay,
            first=8 - experts,
        )
        verify("post.json")
    proof = dict(
        shape=[experts, h, h, k],
        delay=delay,
        mirror=profile == "flow",
        seed=opt.seed,
        loops=blocks,
        warmup=5,
        build_sha256=hashlib.sha256(probe.read_bytes()).hexdigest(),
    )
    (dest / "proof.json").write_text(json.dumps(proof), encoding="utf-8")
    (dest / "order.json").write_text(json.dumps(order), encoding="utf-8")
    export(dest, profile, dest)
    print(json.dumps(summarize(profile, dest), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--profile", choices=MODES, default="flow")
    parser.add_argument("--seed", type=int, default=2222)
    opt = parser.parse_args()
    if opt.device < 0:
        parser.error("select a nonnegative logical device ID")
    collect(opt)
