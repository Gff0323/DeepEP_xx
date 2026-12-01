// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>

namespace MegaMoeImpl {

// One dense local MLP. Gate and Up are separate [M,F] planes.
struct SharedBF16Args {
    uint64_t x, w1, w2, gateUp, activation, output;
    uint64_t dy, dh, dz, dxGate, dxUp, dw1, dw2;
    uint64_t forwardFlags;
    uint32_t m, h, f, recompute;
    float limit;
};

}  // namespace MegaMoeImpl
