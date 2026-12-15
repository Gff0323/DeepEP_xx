// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_CUBE_HD __host_aicore__
#else
#define MEGAMOE_CUBE_HD
#endif

#ifndef DEEPEP_MEGAMOE_W8A8_LOCAL_DW1
#define DEEPEP_MEGAMOE_W8A8_LOCAL_DW1 1
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_OWNER_DX
#define DEEPEP_MEGAMOE_W8A8_OWNER_DX 1
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_OWNER_DX_BATCH
#define DEEPEP_MEGAMOE_W8A8_OWNER_DX_BATCH 4
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_ROTATE_200B
#define DEEPEP_MEGAMOE_W8A8_ROTATE_200B 1
#endif

namespace MegaMoeTrainW8A8 {

constexpr uint32_t kOwnerDxBatch = DEEPEP_MEGAMOE_W8A8_OWNER_DX_BATCH;
static_assert(kOwnerDxBatch == 2 || kOwnerDxBatch == 4 || kOwnerDxBatch == 8);
constexpr uint32_t kOwnerDxCols = 3584 / 256;
constexpr uint32_t kDw1Tiles200B = (2 * 1792 / 256) * kOwnerDxCols;

// DxStart rotates over the cumulative row groups of all nonempty slots.
// Avoid assigning the six largest-K dW remainders to the extra dX workers.
// Rotate the whole permutation together, preserving the dW1/dW2 pairing.
constexpr uint32_t kLargeGuestRows = 32U * 256U;
MEGAMOE_CUBE_HD constexpr uint32_t GuestWeightPhase(uint32_t groups, uint32_t largestGuest)
{
    const uint32_t tail = (groups * kOwnerDxCols) % 32U;
    return largestGuest >= kLargeGuestRows && tail <= 26U ? tail : 0U;
}

// Bits are relative to the first job in this worker's range. Advance the
// cursor exactly once per issued tile, including the look-ahead for prefetch.
struct PendingTiles {
    uint32_t retired;

    MEGAMOE_CUBE_HD constexpr uint32_t Next(uint32_t job, uint32_t step)
    {
        while (retired & 1U) {
            job += step;
            retired >>= 1U;
        }
        retired >>= 1U;
        return job;
    }
};

// First job is always a rotation of [0, 32), so job / 32 is private to
// this Cube, even when adjacent experts start on different Cubes.
MEGAMOE_CUBE_HD constexpr uint32_t OwnedTileMask(uint32_t first, uint32_t jobs)
{
    return first < jobs ? (1U << ((jobs - first + 31U) / 32U)) - 1U : 0U;
}
static_assert(kDw1Tiles200B <= 32U * 31U);

struct ReadyDw1State {
    static constexpr uint32_t slots = 16U;
    uint32_t first[slots]{};
    uint32_t retired[slots]{};
    uint32_t exhausted = 0, xReady = 0, probe = 0;
    uint32_t expert = 0, job = 0, owned = 0;

    MEGAMOE_CUBE_HD constexpr void Retire()
    {
        retired[expert] |= 1U << (job / 32U);
        if (retired[expert] == owned) exhausted |= 1U << expert;
    }
};

// Each Cube has a single monotonically increasing local prefix. When priority
// work drains, the regular dW1 queue takes over at this exact expert and tile.
struct LocalDw1Cursor {
    uint32_t expert = 0, job = UINT32_MAX, xReady = 0;

    MEGAMOE_CUBE_HD constexpr void NextExpert()
    {
        ++expert;
        job = UINT32_MAX;
        xReady = 0;
    }

    MEGAMOE_CUBE_HD constexpr void RetireTile()
    {
        job += 32U;
        if (job >= kDw1Tiles200B) NextExpert();
    }

    MEGAMOE_CUBE_HD constexpr uint32_t Resume(uint32_t slot, uint32_t first) const
    {
        return slot == expert && job != UINT32_MAX ? job : first;
    }
};

// dW2 and dW1 have respectively 2 and 4 extra 256x256 tiles on 32 Cubes.
// Give the five largest padded K values separate groups of six. Traverse
// backwards from Cube 31 for the next five, pairing smaller K with larger K.
MEGAMOE_CUBE_HD constexpr uint32_t WeightStart200B(uint32_t cube, uint32_t order, bool dw1)
{
    const uint32_t phase = order % 10U;
    const uint32_t offset = (phase < 5 ? 6U * phase : 56U - 6U * phase) + (dw1 ? 2U : 0U);
    return (cube + 32U - offset) % 32U;
}

}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_CUBE_HD
