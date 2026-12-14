#pragma once

#include <cstdlib>
#include <string>
#include <string_view>

#include <c10/util/Exception.h>

#include "kernels/mega_moe/common/mega_moe_transport.hpp"

namespace deepep::megamoe {

inline uint32_t W8A8TrainingTransport(uint32_t stages)
{
    stages = MegaMoeTransport::W8A8StageMask(stages);
#ifdef DEEPEP_MEGAMOE_UDMA
    const char* env = std::getenv("DEEPEP_MEGAMOE_W8A8_UDMA_TUNING");
    const std::string_view mode = env ? env : "auto";
    TORCH_CHECK(mode == "auto" || mode == "0" || mode == "1",
                "DEEPEP_MEGAMOE_W8A8_UDMA_TUNING must be auto, 0 or 1");
    if (mode != "0") {
        stages |= MegaMoeTransport::kW8A8UdmaTuning;
    }
#endif
    return stages;
}

// Set on a real launch. Read outside the benchmark loop, without a device fence.
inline thread_local uint32_t flexForwardMask = 0;
inline thread_local uint32_t flexBackwardMask = 0;

inline uint32_t FlexLaunch(uint32_t stages, bool backward, bool eligible)
{
    using namespace MegaMoeTransport;
    const uint32_t transport = W8A8TrainingTransport(stages);
    auto& active = backward ? flexBackwardMask : flexForwardMask;
    active = 0;
    if (!eligible || stages != 31U || kW8A8Default != 31U) return transport;
    auto option = [](const char* name, const char* fallback) -> std::string_view {
        const auto* v = std::getenv(name);
        return v && *v ? v : fallback;
    };
    const auto mode = option("DEEPEP_MEGAMOE_FLEXBAL_PIPELINE", "auto");
    TORCH_CHECK(mode == "auto" || mode == "optimized" || mode == "legacy", "Invalid FlexBal pipeline");
    if (mode == "legacy") return transport;
    uint32_t flags = (backward ? 15U : 31U) << 6;
    auto off = option("DEEPEP_MEGAMOE_FLEXBAL_DISABLE", "");
    while (!off.empty()) {
        const auto comma = off.find(',');
        const auto name = off.substr(0, comma);
        const char* names[] = {"produce", "fix", "combine", "fold", "shared", "grad", "dx", "dp", "owner"};
        unsigned i = 0;
        while (i < 9 && name != names[i]) ++i;
        TORCH_CHECK(i < 9, "Unknown FlexBal component: ", std::string(name));
        if (backward == (i >= 5)) flags &= ~(1U << (6 + (i % 5)));
        if (comma == std::string_view::npos) break;
        off.remove_prefix(comma + 1);
    }
    const auto diag = option("DEEPEP_MEGAMOE_FLEXBAL_DIAGNOSTIC", "none");
    TORCH_CHECK(diag == "none" || diag == "inputs" || diag == "activation" || diag == "publish",
                "Unknown FlexBal diagnostic");
    if (!backward && diag != "none") {
        flags |= diag == "inputs" ? kDiagInputs : diag == "activation" ? kDiagActivation : kDiagPublish;
    }
    active = flags >> 6;
    return transport | flags;
}

}  // namespace deepep::megamoe
