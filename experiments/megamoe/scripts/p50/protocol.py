"""Frozen workload, source-lock, and report contracts for the P50 replay."""

import hashlib
import json
import re
from pathlib import Path


NODE_ORDER = tuple(f"lab1-{node}" for node in (1, 2, 5, 6, 3, 7, 8))
NODE_PATTERN = r"lab(?:1|2|3|9|11|12)-[1235678]"
ROUTE = "routes/dev_p50_corr.npy"
META = "meta/dev_p50_corr.npz"
ROUTE_SHA256 = "6f80711cf8074b2adf8fdda56ec79b68b2e8196e14bfd50ec0fbac214208e1a8"
META_SHA256 = "3079c4839b2e2f0920fa2e37e956c26e66006226c1e59079d35bd5e5ec66fd7f"
P90_ROUTE_SHA256 = "a5094967e6ff29e4471c0ee4222ecb324318b4f91cc52a2ed8a6b0547bd1ed81"
P90_META_SHA256 = "a30081e2d77c782aca4bfe3bee7f33cd71e41baed054d817d2512dd2903c2712"
# Bit 0 is the direct GET capability, followed by these switches in native bit order.
FWD_FLAGS = ("fwd_defer_quiet", "fwd_frontload", "fwd_fold_cutoff", "fwd_fix_carry", "fwd_meta_batch", "fwd_final_packed", "fwd_guest_prefix", "fwd_peer_cut", "fwd_save_batch", "fwd_gmm2_lag2", "fwd_route_split", "fwd_burst8", "fwd_shared_early")
EXTRA_BWD_FLAGS = ("bwd_owner_dp", "bwd_owner_fold", "bwd_dx_32", "bwd_owner_sum", "bwd_guest_pipe", "bwd_dy_pipe", "bwd_owner_balance", "bwd_hp_pipe", "bwd_dx_wide", "bwd_packed_partials", "bwd_grad_first", "bwd_dp_handoff", "bwd_owner_prefetch", "bwd_tail_x", "bwd_dp_overlap")


def workload(lock):
    pair = lock["route_sha256"], lock["meta_sha256"]
    if pair == (P90_ROUTE_SHA256, P90_META_SHA256):
        return "routes/dev_p90.npy", "meta/dev_p90.npz", 77889
    require(pair == (ROUTE_SHA256, META_SHA256), "Unknown or mixed frozen workload")
    return ROUTE, META, 57075


EP = 32
EXPERTS = 256
CAPACITY = 78080
# Expected native defaults, never exported as transport overrides.
TRAIN_POLICIES = {
    "fp32_baseline": (14839, 2494980),
    "fp32_replay": (16119, (111407 & ~32) | (1 << 21)),
}
TRAIN_CAPACITY = 37888
DW_RTOL = 0.02
PEAK_TFLOPS = 864
MODEL_SHAPES = {"200b": (3584, 1792), "1t": (7168, 2560)}
SEED = 20260825
OUTPUTS = ("y", "counts", "dx", "dtopk_weights", "dw1", "dw2", "shared_dw1", "shared_dw2")
SCOPES = ("forward", "backward", "complete")
KERNELS = {"forward": "mega_moe_w8a8_training_forward", "backward": "mega_moe_w8a8_backward"}
RUN_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}"
PROTOCOL_FILES = ("host.py", "controller.py", "p50.sh", "launch.sh", "protocol.py", "worker.py",
                  "quality.py", "verify.py", "owner_cost.py", "placement.py", "render.py", "viewer.tpl", "build_release.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def model_shape(model):
    require(isinstance(model, str) and model in MODEL_SHAPES, "Expected model 200b or 1t")
    return MODEL_SHAPES[model]


def ideal_forward_ms(config):
    # Three 2-FLOP matmuls per active expert, including the always-active shared expert.
    return (6 * config["seq"] * config["hidden"] * config["ffn"] * (config["topk"] + 1)
            / (PEAK_TFLOPS * 10**9))


def rack(node):
    return node.rsplit("-", 1)[0]


def node_order(nodes):
    alternatives = sorted(set(nodes) - set(NODE_ORDER), key=lambda name: (int(rack(name)[3:]), int(name[-1])))
    return (*NODE_ORDER, *alternatives)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def commit_id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{40}", value) is not None


def sha_id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def expected_masks(pipeline):
    return [0, 0] if pipeline == "legacy" else [31, 15]


def expected_forward_flags(lock):
    if lock.get("train_policy"):
        return TRAIN_POLICIES[lock["train_policy"]][0]
    flags = 0
    for bit, key in enumerate(FWD_FLAGS, start=1):
        value = lock.get(key, False if bit > 1 else None)
        require(type(value) is bool, "Expected boolean " + key)
        flags |= int(value) << bit
    if lock["pipeline"] == "legacy":
        require(not flags, "Legacy does not support packed forward options")
        return 0
    hidden, _ = model_shape(lock.get("model", "200b"))
    if (2 * 8 + 4) * hidden * 2 > 224 * 1024:
        flags &= ~(1 << (FWD_FLAGS.index("fwd_shared_early") + 1))
    return 1 | flags


def expected_transport_flags(lock):
    if lock.get("train_policy"):
        return TRAIN_POLICIES[lock["train_policy"]][1]
    require(all(type(lock.get(key)) is bool for key in ("bwd_qp4", "bwd_w1_mte")),
            "Missing or invalid backward transport settings")
    flags = int(lock["bwd_qp4"]) | (int(lock["bwd_w1_mte"]) << 1)
    for bit, key in enumerate(EXTRA_BWD_FLAGS, start=2):
        value = lock.get(key, False)
        require(type(value) is bool, "Invalid " + key)
        flags |= int(value) << bit
    require(not flags or lock["pipeline"] != "legacy", "Backward transport options require auto or optimized")
    hidden, _ = model_shape(lock.get("model", "200b"))
    if hidden == 7168:
        for key in ("bwd_dx_32", "bwd_dx_wide", "bwd_guest_pipe", "bwd_tail_x"):
            flags &= ~(1 << (EXTRA_BWD_FLAGS.index(key) + 2))
    return flags


def phase_config(lock, kind):
    hidden, ffn = model_shape(lock.get("model", "200b"))
    config = dict(
        seq=4096, hidden=hidden, ffn=ffn, expert_per_rank=8, topk=8, seed=SEED,
        timer=kind == "timer", timer_detail=kind == "timer" and lock.get("timer_detail", True),
        warmup=0 if kind == "timer" else 5,
        loops=1 if kind == "timer" else 30, routing_mode="balanced", data_profile="random",
        weight_grad_dtype="bf16", routed_master_dtype="bf16", shared_expert="fused",
        weight_quant="2d", shared_weight_quant="2d", topk_weight_dtype="bf16",
        flexbal=True, flexbal_fixed_owner=False, max_recv_tokens=CAPACITY,
        shared_backward="fused", save_gmm1_output="mxfp8", save_dispatched_x=False,
        shared_precision="mxfp8", shared_activation="swiglu", swiglu_limit=0,
        routed_scaling_factor=1.0, flexbal_proportional=True, compare_fixed_dw=True,
        fuse_shared_and_redispatch=True, topk_weight_values="bf16-rounded", weight_grad_out=True,
        dispatch_bf16=False, save_shared_gate_up=True, forward_dispatch="udma", forward_combine="udma",
        backward_redispatch="udma", backward_dispatch="udma", backward_combine="udma",
        flexbal_planner=lock["planner"], flexbal_locality_quota=False, kernel_benchmark="device",
        routes="/runbench/" + workload(lock)[0], backward_transport_flags=expected_transport_flags(lock),
    )

    if lock.get("train_policy"):
        require((hidden, ffn) == (3584, 1792) and lock["capacity"] == TRAIN_CAPACITY and
                lock["pipeline"] == "auto" and lock["planner"] == "device" and kind == "perf",
                "FP32 replay requires 200B, automatic transport, device planner and Timer OFF")
        config.update(weight_grad_dtype="fp32", swiglu_limit=10.0, routed_scaling_factor=2.5,
                      max_recv_tokens=TRAIN_CAPACITY, weight_provider="slot0", train_policy=lock["train_policy"])
    return config


def identity(lock):
    """Pin the companion capture mode even for the Timer OFF reference."""
    expected_transport_flags(lock)
    extra = {"train_policy": lock["train_policy"]} if lock.get("train_policy") else {}
    return extra | {key: lock[key] for key in (
        "commit", "tree", "nodes", "image", "pipeline", "planner", "protocol", "route_sha256",
        "meta_sha256", "capacity", "frames", "bwd_qp4", "bwd_w1_mte",
    )} | {"timer_detail": lock.get("timer_detail", True),
          "model": lock.get("model", "200b")} | {key: lock[key] for key in (*EXTRA_BWD_FLAGS, *FWD_FLAGS) if key in lock}


def validate_reference(lock, prior):
    expected = identity(lock)
    previous = identity(prior)
    mismatch = [name for name in expected if expected[name] != previous.get(name)]
    require(not mismatch, "Performance reference differs in " + ", ".join(mismatch))


def validate_proof(proof, lock):
    require(proof.get("commit") == lock["commit"] and proof.get("tree") == lock["tree"],
            "Wheel proof does not match pinned commit and source tree")
    require(sha_id(proof.get("wheel_sha256")), "Missing wheel hash")
    hashes = proof.get("native_payload", {})
    require(isinstance(hashes, dict) and len(hashes) == 3, "Wheel proof needs three native payloads")
    for path, digest in hashes.items():
        parts = Path(path).parts
        require(bool(parts) and ".." not in parts and not Path(path).is_absolute() and sha_id(digest),
                "Invalid native payload proof")
