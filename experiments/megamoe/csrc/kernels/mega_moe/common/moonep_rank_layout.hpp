#pragma once
#include "mega_moe_balance_layout.hpp"
namespace MegaMoeBalance {
// EP8 histogram and its own arrival/counter lines. The pure-vector planner
// must not advance the epochs of the mixed-core weight/gradient kernels.
constexpr uint32_t kRankBlocks = 32;
constexpr uint32_t kRankCountOffset = 512 + kRankBlocks * 64;
constexpr uint32_t kRankWindowBytes = kRankCountOffset + kMaxWorld * kMaxHomeExperts * 4;
struct RankWorkspace {
    int sources, prefix, balance, transfers, alloc, boundaries, slots, coreCounts, status, size;
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
    __host_aicore__
#endif
    constexpr explicit RankWorkspace(int e)
        : sources(0), prefix(8*e), balance(prefix+e), transfers(balance+8),
          alloc(transfers+64), boundaries(alloc+8*e), slots(boundaries+8*e),
          coreCounts(slots+8*e), status(coreCounts+56*(e+8)), size(status+8) {}
};
} // namespace MegaMoeBalance

