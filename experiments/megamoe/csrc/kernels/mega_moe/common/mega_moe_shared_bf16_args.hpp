// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>

namespace MegaMoeImpl {

constexpr uint32_t kSharedActivationRows = 512;

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
inline constexpr uint32_t SharedActivationChunks(uint32_t rows)
{
    return 1 + (rows - 1) / kSharedActivationRows;
}

// One dense local MLP. Gate and Up are separate [M,F] planes.
struct SharedBF16Args {
    uint64_t x, w1, w2, gateUp, activation, output;
    uint64_t dy, dh, dz, dx, dw1, dw2;
    uint64_t forwardFlags;
    uint64_t plannerStatus;  // One completion word per rank, also indicates precomputed Gate/Up.
    uint32_t m, h, f, recompute;
    float limit;
};

}  // namespace MegaMoeImpl
