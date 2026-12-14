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
    const bool legacy = std::string_view(argv[2]) == "legacy";
    struct Tiling {
        uint8_t udmaStages;
        bool topkWeightsPrefetch;
        uint32_t mGroupsPerWave = 6, scratchWaveSlots = 0;
        uint32_t bs = 4096, topK = 8, moeExpertPerRank = 8, hiddenDim = 2 * 1792, aicNum = 32, h = 3584;
    };
    auto configure = [](Tiling t) {
        deepep::megamoe::ConfigureW8A8Dispatch(t);
        return t;
    };
    for (uint32_t mask = 0; mask < 256; ++mask) {
        uint8_t stages;
        try {
            stages = deepep::megamoe::W8A8TrainingTransport(mask);
        } catch (const std::runtime_error&) {
            return expected == "error" ? 0 : 1;
        }
        assert(expected != "error");
        const bool tuned = expected != "off";
        const bool scheduled = expected == "on";
        assert(stages == ((mask & 31U) | (tuned ? kW8A8UdmaTuning : 0U) | (scheduled ? kW8A8UdmaSchedule : 0U)));
        assert(UseW8A8UdmaTuning(stages) == tuned);
        assert(UseW8A8UdmaSchedule(stages) == scheduled);
        assert(UseTunedDispatchWindow(Tiling{stages, true}) == (tuned && (mask & ForwardDispatch)));
        assert(!UseTunedDispatchWindow(Tiling{stages, false}));
        // The upstream schedule and the two FlexBal masks occupy disjoint
        // bits. A large native receive window must never enter the four-wave
        // delayed-quiet path. Widening source-owned dY is independent.
        if (mask == 31U) {
            using namespace deepep::megamoe;
            const bool active = !legacy && kW8A8Default == 31U;
            assert(FlexLaunch(mask, false, false, false) == stages);
            const uint32_t fwd = FlexLaunch(mask, false, true, true);
            const uint32_t bwd = FlexLaunch(mask, true, true, true);
            assert((fwd >> kFlexShift) == (active ? 31U : 0U));
            assert((bwd >> kFlexShift) == (active ? 15U : 0U));
            assert(flexForwardMask == (fwd >> kFlexShift) && flexBackwardMask == (bwd >> kFlexShift));
            assert(!UseW8A8UdmaSchedule(fwd));
            assert(UseW8A8UdmaSchedule(bwd) == (active && scheduled));
            assert(!UseW8A8UdmaSchedule(FlexLaunch(mask, true, false, true)));
            assert(flexBackwardMask == 0);
        }
        const bool wide = scheduled && (mask & ForwardDispatch);
        const uint32_t fixed = scheduled ? 48U : 24U;
        for (uint32_t ep : {16U, 32U, 64U, 128U}) {
            const auto p2 = configure({stages, true, 6, 0, 4096, 8, 256U / ep});
            const auto p1 = configure({stages, true, 4, 0, 4096, 6, 384U / ep, 2 * 2304, 32, 7168});
            const bool join = wide && ep >= 32;
            assert(UsePhasedDispatch(p1) == join && UsePhasedDispatch(p2) == join);
            assert(p2.mGroupsPerWave == (join ? 16U : wide ? 8U : 6U));
            assert(p1.mGroupsPerWave == (join ? 8U : 4U));
            assert(TunedDispatchWindowRows(p2) == (join ? 128U : wide ? 64U : fixed));
            assert(TunedDispatchWindowRows(p1) == (join ? 64U : fixed));
        }
        assert(configure({stages, false}).mGroupsPerWave == 6);
        assert(configure({stages, true, 6, 3}).mGroupsPerWave == 6);  // ring stride fixed at plan time
        assert(configure({stages, true, 6, 0, 4095}).mGroupsPerWave == 6);
        const auto regular = configure({stages, true, 6, 0, 6144});
        assert(regular.mGroupsPerWave == (wide ? 12U : 6U));
        assert(TunedDispatchWindowRows(regular) == (wide ? 96U : fixed));
        const auto eight = configure({stages, true, 8, 3});
        assert(!UsePhasedDispatch(eight) && TunedDispatchWindowRows(eight) == (scheduled ? 64U : 24U));
        const auto natural = configure({stages, true, 16});
        assert(!UsePhasedDispatch(natural));
        assert(TunedDispatchWindowRows(natural) == fixed);
        Tiling extra_round{stages, true};
        extra_round.aicNum = 24;
        assert(configure(extra_round).mGroupsPerWave == 6);
        assert(configure({stages, true, 0}).mGroupsPerWave == 0);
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
    tuning = "DEEPEP_MEGAMOE_W8A8_UDMA_TUNING"
    schedule = "DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE"
    for mode in (None, "auto", "1", "0", "bad"):
        for policy in (None, "1", "0", "bad"):
            env = os.environ.copy()
            for key, value in ((tuning, mode), (schedule, policy)):
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
            if not udma:
                expected = "off"
            elif "bad" in (mode, policy):
                expected = "error"
            elif mode == "0":
                expected = "off"
            else:
                expected = "legacy" if policy == "0" else "on"
            for key in ("DEEPEP_MEGAMOE_FLEXBAL_DISABLE", "DEEPEP_MEGAMOE_FLEXBAL_DIAGNOSTIC"):
                env.pop(key, None)
            for pipeline in ("auto", "legacy", "optimized"):
                env["DEEPEP_MEGAMOE_FLEXBAL_PIPELINE"] = pipeline
                subprocess.run([str(output), expected, pipeline], env=env, check=True, timeout=10)
