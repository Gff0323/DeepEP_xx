"""Exercise FlexBal runner selection and provider arguments without torch or an NPU."""

from contextlib import nullcontext
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


def load_runner(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load_runner("run_flexbal_training")


def parse(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["runner", "--output", "unused", "--flexbal", *flags])
    return runner.arguments()


@pytest.mark.parametrize("routed", ["bf16", "mxfp8", "none"])
@pytest.mark.parametrize("shared", ["bf16", "mxfp8", "none"])
def test_independent_save_modes(monkeypatch, routed, shared):
    args = parse(monkeypatch, "--fuse-shared-and-redispatch", "--save-gmm1-output", routed,
                 "--shared-gmm1-save-type", shared)
    assert args.save_gmm1_output == routed
    assert args.save_shared_gate_up == (shared != "none")
    assert runner.shared_quantization(args) == "2d"
    assert runner.shared_mx_options(args, object(), lambda: "merged") == {
        "forward_activation": None, "backward_activation": None, "save_mode": shared, "dx_mode": "merged"
    }


def test_legacy_flags(monkeypatch):
    args = parse(monkeypatch)
    assert (args.save_gmm1_output, args.shared_gmm1_save_type) == ("mxfp8", "bf16")
    assert parse(monkeypatch, "--no-save-shared-gate-up").shared_gmm1_save_type == "none"
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--no-save-shared-gate-up", "--shared-gmm1-save-type", "bf16")
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--shared-expert", "separate", "--shared-gmm1-save-type", "mxfp8")


@pytest.mark.parametrize("independent,mode", [(0, "split"), (1, "merged")])
def test_fused_shared_dx_uses_wheel_tuning(monkeypatch, tmp_path, independent, mode):
    native = load_runner("run_training")
    spec = SimpleNamespace(origin=str(tmp_path / "__init__.py"))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    (tmp_path / "_build_info.json").write_text(
        '{"megamoe":{"w8a8_tuning":{"INDEPENDENT_SCALE":%d}}}' % independent, encoding="utf-8"
    )
    args = parse(monkeypatch, "--fuse-shared-and-redispatch", "--weight-quant", "1d")
    assert runner.shared_quantization(args) == "1d"
    assert runner.shared_mx_options(args, object(), native.native_shared_dx_mode)["dx_mode"] == mode


@pytest.mark.parametrize("external", ["forward", "backward"])
def test_framework_half_honors_call_time_clamp(monkeypatch, external):
    def enqueue(stream, activation, *args):
        return activation(1, 2), args

    fake = SimpleNamespace(enqueue_shared_forward=enqueue, enqueue_shared_backward=enqueue)
    monkeypatch.setitem(sys.modules, "deep_ep_experimental.megamoe._w8a8", fake)
    args = parse(monkeypatch, "--shared-expert", "separate" if external == "forward" else "fused",
                 "--shared-backward", "fused" if external == "forward" else "framework",
                 "--swiglu-limit", "10")
    op = SimpleNamespace()
    branch = SimpleNamespace(on_stream=lambda *args: nullcontext())

    def activate(gate, up, limit=args.swiglu_limit):
        return gate, up, limit

    runner.bind_shared_callbacks(op, args, branch, object(), activate)
    options = runner.shared_mx_options(args, activate, lambda: "merged")
    assert runner.shared_quantization(args) == "1d"
    assert options[external + "_activation"] is activate
    if external == "forward":
        assert options["dx_mode"] == "merged"
        assert op.shared_forward(1, 2, 3, True, 4.5) == ((1, 2, 4.5), (1, 2, 3, True))
    else:
        assert options["dx_mode"] == "split"
        assert op.shared_backward(1, 2, 3, 4, 5, 0.0) == ((1, 2, 0.0), (1, 2, 3, 4, 5))
