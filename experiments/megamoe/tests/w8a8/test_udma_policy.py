"""Exercise the training transport policy without an NPU or a PyTorch installation."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("udma", [False, True])
def test_training_udma_policy(tmp_path, udma):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    # Substitute just the exception macro. The policy and device-side predicates are real headers.
    check = tmp_path / "c10/util/Exception.h"
    check.parent.mkdir(parents=True)
    check.write_text(
        "#include <stdexcept>\n"
        "#define TORCH_CHECK(ok, msg) do { if (!(ok)) throw std::runtime_error(msg); } while (false)\n"
    )
    source = tmp_path / "policy.cpp"
    source.write_text(
        r'''
#include "w8a8_udma_policy.hpp"
#include <cassert>

int main(int, char** argv) {
    using namespace MegaMoeTransport;
    const std::string_view expected = argv[1];
    struct Tiling { uint32_t udmaStages; bool topkWeightsPrefetch; };
    for (uint32_t mask = 0; mask < 64; ++mask) {
        uint32_t stages;
        try {
            stages = deepep::megamoe::W8A8TrainingTransport(mask);
        } catch (const std::runtime_error&) {
            return expected == "error" ? 0 : 1;
        }
        assert(expected != "error");
        const bool tuned = expected == "on";
        assert(stages == ((mask & 31U) | (tuned ? kW8A8SmallHiddenTuning : 0U)));
        assert(UseW8A8SmallHiddenTuning(stages) == tuned);
        assert(UseSmallRecordDispatchWindow(Tiling{stages, true}) == (tuned && (mask & ForwardDispatch)));
        assert(!UseSmallRecordDispatchWindow(Tiling{stages, false}));
    }
}
'''
    )
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    output = tmp_path / ("policy.exe" if os.name == "nt" else "policy")
    flags = ["-DDEEPEP_MEGAMOE_UDMA"] if udma else []
    subprocess.run(
        [compiler, "-std=c++17", *flags, f"-I{tmp_path}", f"-I{csrc}", str(source), "-o", str(output)],
        check=True,
        timeout=90,
    )
    env = os.environ.copy()
    key = "DEEPEP_MEGAMOE_W8A8_SMALL_H_UDMA"
    env.pop(key, None)
    for mode, expected in ((None, "on"), ("auto", "on"), ("1", "on"), ("0", "off"), ("bad", "error")):
        if mode is not None:
            env[key] = mode
        subprocess.run([str(output), expected if udma else "off"], env=env, check=True, timeout=10)
