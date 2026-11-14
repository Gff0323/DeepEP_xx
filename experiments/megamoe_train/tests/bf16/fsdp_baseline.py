"""FSDPTurbo all2all adapter. Reuses the existing runner's timing and reports."""

import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def profile_config():
    return json.loads(Path(__file__).with_name("fsdp_compare_case.json").read_text(encoding="utf-8"))


def apply_profile(parser, args, argv):
    config = profile_config()
    owned = {"--" + key.replace("_", "-") for key in config["parameters"]} | {"--gmm-n"}
    if any(token.partition("=")[0] in owned for token in argv):
        parser.error("--fsdp-profile defines the case; omit shape/routing overrides")
    if args.baseline_impl != "fsdp_all2all" and any(t.startswith("--baseline-impl") for t in argv):
        parser.error("--fsdp-profile uses fsdp_all2all")
    for key, value in config["parameters"].items():
        setattr(args, key, value)
    args.baseline_impl = "fsdp_all2all"
    if args.describe and args.devices is None:
        args.devices = list(range(config["ep_size"]))  # Description only, not a device allocation.


def validate_options(parser, args, world, explicit_devices):
    if args.suite or args.diagnose_mxfp8 or args.atk_ratios or args.baseline != "on":
        parser.error("fsdp_all2all supports standalone performance cases with --baseline on")
    if not args.describe and (args.skip != "precision" or not explicit_devices):
        parser.error("fsdp_all2all requires --skip precision and explicit physical devices")
    if world != len(args.devices) or (args.fsdp_profile and world != 8):
        parser.error("Requires single-node EP; the profiling case requires 8 devices")
    required = dict(
        routing_mode="fsdp_fixed",
        data_profile="equal_weights",
        routed_scaling_factor=1.0,
        topk_weight_dtype="fp32",
        topk_weight_values="full-precision",
        save_gmm1_output="bf16",
    )
    if any(getattr(args, key) != value for key, value in required.items()):
        parser.error("Use --fsdp-profile, or fsdp_fixed/equal_weights with full FP32 p, scale=1 and save=bf16")
    if args.local_mem_size is not None and args.local_mem_size < profile_window_bytes(args, world):
        parser.error("local-mem-size is smaller than the FSDPTurbo communication window")
    if not args.fsdp_root:
        parser.error("fsdp_all2all requires --fsdp-root")
    try:
        source_identity(args.fsdp_root)
    except (OSError, ValueError) as error:
        parser.error(str(error))


def source_identity(root):
    root = Path(root).resolve(strict=True)
    source = profile_config()["fsdp_source"]
    for relative, expected in source["files"].items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"FSDPTurbo snapshot mismatch: {relative}")
    return {"root": str(root), "recorded_revision": source["revision"], "files_sha256": source["files"]}


def fixed_counts(tokens, topk, experts, world):
    """Original fixed routing: ids[token,choice]=(token+choice)%experts."""
    counts = [0] * experts
    for token in range(tokens):
        for choice in range(topk):
            counts[(token + choice) % experts] += world
    local = experts // world
    return [counts[rank * local : (rank + 1) * local] for rank in range(world)]


def profile_capacity(args, world):
    experts = world * args.expert_per_rank
    per_expert = ((args.seq + experts - 1) // experts) * args.topk
    rows = min(args.seq * world * min(args.expert_per_rank, args.topk), experts * per_expert)
    return (rows + 127) // 128 * 128


def profile_window_bytes(args, world):
    def align(value, size):
        return (value + size - 1) // size * size

    metadata = 72 * 1024 + world * align(world * args.expert_per_rank, 128) * 4
    metadata += align(world * 64, 512) + align(72 * 4, 512)
    return align(metadata + 4 * args.seq * args.topk * args.hidden + align(2 * args.seq * args.topk, 512), 2 << 20)


def describe(args):
    world = len(args.devices)
    return {
        "execution": "DESCRIPTION_ONLY_NO_TORCH_NO_DEVICE",
        "parameters": {key: getattr(args, key) for key in profile_config()["parameters"]},
        "ep_size": world,
        "capacity": profile_capacity(args, world),
        "shmem_bytes": args.local_mem_size or profile_window_bytes(args, world),
        "received_rows_per_rank": [
            sum(row) for row in fixed_counts(args.seq, args.topk, world * args.expert_per_rank, world)
        ],
        "fsdp_source": source_identity(args.fsdp_root),
    }


class FsdpAdapter:
    def __init__(self, op, tensors, capacity, args, group):
        import torch
        import torch.distributed as dist

        self.x, ids, self.p, self.w1, self.w2, self.dy = tensors
        self.ids = ids.long()
        self.identity = source_identity(args.fsdp_root)
        root = Path(self.identity["root"])
        loaded = sys.modules.get("fsdp_turbo")
        if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(root):
            raise RuntimeError("Another FSDPTurbo is already imported; restart with the specified source")
        # Includes lazy imports during forward: do not write caches into external sources.
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(root))
        try:
            ep = importlib.import_module("fsdp_turbo.distributed.expert_parallel.expert_parallel")
            mega = importlib.import_module("fsdp_turbo.distributed.expert_parallel.dispatcher_mega_moe")
            for name in ("grouped_matmul", "permute", "clipped_swiglu", "swiglu"):
                importlib.import_module(f"fsdp_turbo.ops.npu.{name}")
        finally:
            sys.path.remove(str(root))
        utils = importlib.import_module("fsdp_turbo.distributed.expert_parallel.utils")
        if ep.SKIP_MOE_PAD_TOKENS or utils.EP_BINCOUNT_DISPATCH:
            raise RuntimeError("This comparison requires the profiling run's default padding/counting settings")

        module = torch.nn.Module()
        module.hidden_dim = args.hidden
        module.num_global_experts = dist.get_world_size(group) * args.expert_per_rank
        module.expert_ids_per_ep_rank = torch.arange(
            module.num_global_experts, dtype=torch.int32, device=self.x.device
        ).remainder(args.expert_per_rank)
        module.gate_up_proj, module.down_proj = self.w1, self.w2
        module.limit, module.alpha = args.swiglu_limit or None, None
        module.act_fn, module.use_fused_clipped_swiglu = torch.nn.functional.silu, True
        self.module = module
        plan = SimpleNamespace(fixed_router=True, use_fused_ops=True, use_swiglu=True)
        self.all2all = ep.get_experts_forward_fn(group, plan, dispatcher="all2all")

        def forward(layer, hidden, indices, probabilities, gate_up, down):
            y, self.counts = op(
                hidden,
                indices,
                probabilities,
                gate_up,
                down,
                capacity,
                swiglu_limit=args.swiglu_limit,
                save_gmm1_output="bf16",
            )
            return y, self.counts

        self.megamoe = mega.get_mega_moe_forward_fn(SimpleNamespace(forward=forward), layer=0, fixed_router=True)

    def reset(self):
        for leaf in (self.x, self.p, self.w1, self.w2):
            leaf.grad = None

    def forward(self, backend):
        self.reset()
        function = self.all2all if backend == "baseline" else self.megamoe
        return function(self.module, self.x, self.ids, self.p)

    def check(self, backend, expected):
        import torch

        output = self.forward(backend)
        output.backward(self.dy)
        torch.npu.synchronize()
        if any(
            value is None or not bool(torch.isfinite(value).all().item())
            for value in (output, self.x.grad, self.w1.grad, self.w2.grad)
        ):
            raise RuntimeError(f"{backend}: missing/non-finite output or gradient")
        # Original debug fixed_router replaces p with constants under no_grad.
        if self.p.grad is not None:
            raise RuntimeError("Fixed routing should disconnect the original router p")
        if backend == "megamoe" and not torch.equal(self.counts.cpu().long(), torch.tensor(expected)):
            raise RuntimeError("Unexpected MegaMoE expert counts")
        self.reset()


def measure_fsdp(op, tensors, capacity, args, group, bench_scope, event_stats):
    import torch
    import torch.distributed as dist

    world, rank = dist.get_world_size(), dist.get_rank()
    adapter = FsdpAdapter(op, tensors, capacity, args, group)
    expected = fixed_counts(args.seq, args.topk, world * args.expert_per_rank, world)[rank]
    results = {}
    for backend in ("megamoe", "baseline"):
        adapter.check(backend, expected)

        def forward():
            return adapter.forward(backend)

        def complete():
            output = forward()
            output.backward(adapter.dy)

        results[backend] = {}
        results[backend]["memory"] = {}
        for name, body, prepare in (
            ("forward", lambda state: forward(), None),
            ("backward", lambda state: state.backward(adapter.dy), forward),
            ("complete", lambda state: complete(), None),
        ):
            torch.npu.synchronize()
            before = torch.npu.memory_stats()
            torch.npu.reset_peak_memory_stats()
            results[backend][f"{name}_ms"] = event_stats(bench_scope(body, prepare, args))
            after = torch.npu.memory_stats()
            results[backend]["memory"][name] = {
                "num_alloc_retries": after["num_alloc_retries"] - before["num_alloc_retries"],
                "num_ooms": after["num_ooms"] - before["num_ooms"],
                "peak_allocated_bytes": after["allocated_bytes.all.peak"],
                "peak_reserved_bytes": after["reserved_bytes.all.peak"],
                "scope": "warmup_and_measured_iterations_including_backward_prepare",
            }
            print(f"[MEMORY] rank={rank} backend={backend} scope={name} {results[backend]['memory'][name]}", flush=True)
        adapter.check(backend, expected)
    adapter.check("megamoe", expected)
    return {
        "operator": "megamoe_fsdp_adapter",
        "warmup": args.warmup,
        "loops": args.loops,
        **results["megamoe"],
        "baseline": {
            "status": "RUN",
            "implementation": "fsdp_all2all",
            **results["baseline"],
            "speedup": {
                name: results["baseline"][f"{name}_ms"]["median"]
                / max(results["megamoe"][f"{name}_ms"]["median"], 1e-9)
                for name in ("forward", "backward", "complete")
            },
        },
        "comparison": {
            "scope": "fsdp_integration",
            "fsdp_source": adapter.identity,
            "notes": "Original adapters include fixed routing, casts and weight clones. No FFN checkpoint. "
            "Fixed routing disconnects original p; this is finite/count checking, not precision validation. "
            "SHMEM remains resident during both measurements. Installed wheel identity is recorded separately.",
        },
    }, adapter.counts
