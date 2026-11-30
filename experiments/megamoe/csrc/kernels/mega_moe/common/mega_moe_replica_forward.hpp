// Copyright (c) 2026, DeepEP contributors.
// Bounded replica-weight service for the BF16 Wave forward.

#pragma once

#include <cstdint>
#include "mega_moe_bf16_wave_plan.hpp"
#include "mega_moe_balance_layout.hpp"

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGA_MOE_REPLICA_HOST_DEVICE __host_aicore__
#else
#define MEGA_MOE_REPLICA_HOST_DEVICE
#endif

namespace MegaMoeReplicaForward {

constexpr uint32_t kDescriptorWords = MegaMoeBalance::kForwardDescriptorWords;
constexpr uint32_t kReadyLineWords = MegaMoeBalance::kReadyLineInts;
constexpr uint32_t kCopyElements = MegaMoeBalance::kCopyElements;  // One bounded 8 KiB BF16 transfer.

// The existing AIV1 Dispatch, Combine, index and TopK-weight scratch remain
// live. Reserve our copy buffer after all of them, below the metadata region.
MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint64_t CopyUbBase(uint32_t hidden)
{
    return 8ULL * ((hidden + 31U) / 32U * 32U) + MegaMoeBF16Impl::Wave::kWeightUbBytes;
}

MEGA_MOE_REPLICA_HOST_DEVICE constexpr bool ScratchFits(uint32_t hidden, uint32_t world, uint32_t experts)
{
    return MegaMoeBF16Impl::Wave::ScratchFits(hidden, world, experts) &&
           CopyUbBase(hidden) + kCopyElements * sizeof(uint16_t) <=
           MegaMoeBF16Impl::Wave::MetadataUbBase(world, experts);
}

// Shared with the CPU protocol test. Each worker owns disjoint strided
// chunks, and advancing is independent of Dispatch/Combine ring credits.
struct CopyCursor {
    uint32_t physical, firstExpert, worker, workers;
    uint64_t hidden, ffn, offset;
    uint32_t ordinal = 0;

    MEGA_MOE_REPLICA_HOST_DEVICE constexpr CopyCursor(uint32_t slots, uint32_t first, uint32_t workerIndex,
                                                      uint32_t workerCount, uint32_t h, uint32_t f)
        : physical(slots), firstExpert(slots ? first % slots : 0U), worker(workerIndex), workers(workerCount),
          hidden(h), ffn(f), offset(uint64_t(workerIndex) * kCopyElements)
    {
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr bool Pending() const { return ordinal < 2U * physical; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint32_t Matrix() const { return ordinal / physical; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint32_t Slot() const
    {
        return (firstExpert + ordinal % physical) % physical;
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint64_t Elements() const
    {
        return hidden * ffn * (Matrix() == 0U ? 2U : 1U);
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint32_t Count() const
    {
        return offset >= Elements() ? 0U : static_cast<uint32_t>(
            Elements() - offset < kCopyElements ? Elements() - offset : kCopyElements);
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr void AdvanceChunk()
    {
        offset += uint64_t(workers) * kCopyElements;
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr void AdvanceMatrix()
    {
        ++ordinal;
        offset = uint64_t(worker) * kCopyElements;
    }
};

#if defined(__NPU_DEVICE__)

// BalancePlan owns the descriptor ABI. All eight words are immutable for a
// forward: base offset, W1 offset, W2 offset, physical-map pointer, ready
// pointer, home experts, physical experts, AIV1 workers. Offsets are bytes;
// W1/W2 offsets are relative to the appended balance region at base offset.
struct Descriptor {
    uint64_t baseOffset = 0, weightOffset[2] = {0, 0};
    __gm__ int32_t* map = nullptr;
    __gm__ int32_t* ready = nullptr;
    uint32_t home = 0, physical = 0, workers = 0;

    __aicore__ inline explicit Descriptor(GM_ADDR address)
    {
        if (address == nullptr) return;
        auto* words = reinterpret_cast<__gm__ uint64_t*>(address);
        baseOffset = words[MegaMoeBalance::kBaseOffset];
        weightOffset[0] = words[MegaMoeBalance::kWeight1Offset];
        weightOffset[1] = words[MegaMoeBalance::kWeight2Offset];
        map = reinterpret_cast<__gm__ int32_t*>(words[MegaMoeBalance::kPhysicalMap]);
        ready = reinterpret_cast<__gm__ int32_t*>(words[MegaMoeBalance::kReady]);
        home = static_cast<uint32_t>(words[MegaMoeBalance::kHomeExperts]);
        physical = static_cast<uint32_t>(words[MegaMoeBalance::kPhysicalExperts]);
        workers = static_cast<uint32_t>(words[MegaMoeBalance::kAicWorkers]);
    }

    __aicore__ inline __gm__ int32_t* Ready(uint32_t matrix, uint32_t slot, uint32_t worker) const
    {
        return ready + ((uint64_t(matrix) * physical + slot) * workers + worker) * kReadyLineWords;
    }
};

__aicore__ inline bool IsReplica(GM_ADDR address, uint32_t slot)
{
    if (address == nullptr) return false;
    auto* words = reinterpret_cast<__gm__ uint64_t*>(address);
    return slot >= words[MegaMoeBalance::kHomeExperts];
}

__aicore__ inline void WaitWeight(GM_ADDR address, uint32_t matrix, uint32_t slot)
{
    if (address == nullptr) return;
    const Descriptor descriptor(address);
    if (slot < descriptor.home) return;  // The caller materialized home weights before launch.
    for (uint32_t worker = 0; worker < descriptor.workers; ++worker) {
        while (AscendC::ReadGmByPassDCache(descriptor.Ready(matrix, slot, worker)) != 1) {
        }
    }
    AscendC::SyncFunc<AscendC::HardEvent::S_MTE2>();
}

// Every AIV1 worker has its own cursor and 64-byte completion line. No service
// step waits for another core, an AIC, or an activation/slot credit. This is
// essential when the first rotated Wave is a replica or the X ring is full.
// W1 matrices are serviced first, then W2; both modes keep making progress
// even while an AIC is stalled on the other projection.
class CopyService {
public:
    __aicore__ inline CopyService(GM_ADDR address, uint32_t rank, uint32_t hidden, uint32_t ffn,
                                  uint32_t worker, uint32_t firstExpert)
        : descriptor_(address), rank_(rank), hidden_(hidden), worker_(worker),
          cursor_(descriptor_.physical, firstExpert, worker, descriptor_.workers, hidden, ffn)
    {
    }

    __aicore__ inline bool Pending() const
    {
        return descriptor_.ready != nullptr && cursor_.Pending();
    }

    __aicore__ inline bool Step(GM_ADDR const* peerWindows, GM_ADDR weight1, GM_ADDR weight2)
    {
        if (!Pending()) return false;
        const uint32_t matrix = cursor_.Matrix();
        const uint32_t slot = cursor_.Slot();
        if (slot < descriptor_.home) {
            cursor_.AdvanceMatrix();
            return true;
        }
        const int32_t logical = AscendC::ReadGmByPassDCache(
            descriptor_.map + uint64_t(rank_) * descriptor_.physical + slot);
        if (logical < 0) {
            cursor_.AdvanceMatrix();
            return true;
        }
        const uint64_t elements = cursor_.Elements();
        if (cursor_.Count() != 0U) {
            const uint32_t count = cursor_.Count();
            const uint32_t source = static_cast<uint32_t>(logical) / descriptor_.home;
            const uint32_t expert = static_cast<uint32_t>(logical) % descriptor_.home;
            AscendC::GlobalTensor<bfloat16_t> input, output;
            input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                peerWindows[source] + descriptor_.baseOffset + descriptor_.weightOffset[matrix]) +
                uint64_t(expert) * elements + cursor_.offset);
            output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(matrix == 0U ? weight1 : weight2) +
                                   uint64_t(slot) * elements + cursor_.offset);
            input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::LocalTensor<bfloat16_t> scratch{
                AscendC::TPosition::VECIN, static_cast<uint32_t>(CopyUbBase(hidden_)), kCopyElements};
            AscendC::DataCopy(scratch, input, count);
            AscendC::SyncFunc<AscendC::HardEvent::MTE2_MTE3>();
            AscendC::DataCopy(output, scratch, count);
            // Publish only after the actual destination writes have retired.
            AscendC::SyncFunc<AscendC::HardEvent::MTE3_S>();
            cursor_.AdvanceChunk();
        }
        if (cursor_.Count() == 0U) {
            // Include workers with no chunks: every consumer waits for exactly
            // descriptor.workers producer lines, with no collective barrier.
            AscendC::WriteGmByPassDCache(descriptor_.Ready(matrix, slot, worker_), int32_t(1));
            cursor_.AdvanceMatrix();
        }
        return true;
    }

private:
    Descriptor descriptor_;
    uint32_t rank_, hidden_, worker_;
    CopyCursor cursor_;
};

#endif  // __NPU_DEVICE__

}  // namespace MegaMoeReplicaForward

#undef MEGA_MOE_REPLICA_HOST_DEVICE
