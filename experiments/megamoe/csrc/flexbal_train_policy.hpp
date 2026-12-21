// Copyright (c) 2026, FlexBal contributors
#pragma once

#include "kernels/mega_moe/common/mega_moe_forward_transport.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_backward_params.hpp"

namespace deepep::megamoe::flexbal {
using namespace MegaMoeTransport;
using namespace MegaMoeTrainW8A8;

// Physical execution has one guest slot per home expert. Never infer the
// logical E from a partial batch or an active-expert count.
constexpr bool FitsTrainingShape(int64_t world, int64_t slots, int64_t m, int64_t k, int64_t h, int64_t f)
{
    return MegaMoeBalance::SupportsWorldSize(world) && (world & (world - 1)) == 0 &&
           slots == 2 * (256 / world) && MegaMoeBalance::FitsBalanceSlots(world, slots / 2, slots / 2) && m == 4096 && k == 8 &&
           ((h == 3584 && f == 1792) || (h == 7168 && f == 2560));
}

// Dispatch, Combine, replay, dY and dX all use UDMA. The W1.T
// replica read is a distinct internal operation on the MTE path.
constexpr uint32_t kForwardPipeline = kFlexProduce | kFlexFix | kFlexCombine | kFlexFold | kFlexShared;
constexpr uint32_t kBackwardPipeline = kFlexGrad | kFlexDx | kFlexDp | kFlexOwner;
constexpr uint32_t kForwardPolicy = kFlexDirectRows | kFlexDeferQuiet | kFlexFrontload | kFlexFixCarry |
    kFlexMetaBatch | kFlexFinalPacked | kFlexGuestPrefix | kFlexSaveBatch | kFlexGmm2Lag2 |
    kFlexRouteSplit | kFlexBurst8 | kFlexSharedEarly;
constexpr uint32_t kBackwardPolicy = kRotateTokenQp4 | kReplicaW1Mte | kOwnerDp | kOwnerFold | kOwnerSum |
    kOwnerBalance | kHpPipe | kGradFirst | kDpHandoff | kTailX | kDpOverlap;

// Deterministic launch-wide capability checks also apply to diagnostic
// overrides. No rank-local load, receipt, or timing input may enter these.
constexpr uint32_t EligibleBackwardFlags(const TrainParams& a, uint32_t flags)
{
    // SUM takes G2_SEQUENCE slots 0/1, dP 2/3, fold 4 and paired work donation 5.
    // Wide owners reuse their queue in batches after publishing all producers.
    // They have no early handoff or partner queue.
    if (a.experts > 2U * MegaMoeBalance::kMaxHomeExperts)
        flags &= ~(kOwnerDp | kOwnerBalance | kOwnerFold | kGradFirst | kDpHandoff | kDpOverlap | kTailX);
    if (a.experts < 6U) flags &= ~kOwnerBalance;
    if (a.experts < 5U) flags &= ~kOwnerFold;
    if (a.experts < 4U || a.topkWeightType || !FitsDpPage(a.ffn, a.mapStride))
        flags &= ~(kOwnerDp | kOwnerBalance | kGradFirst | kDpHandoff | kDpOverlap);
    if (a.fp32WeightGrad) flags &= ~(kOwnerSum | kOwnerPrefetch | kPackedPartials);
    if (UsesSplitDxRows(a.hidden)) flags &= ~(kDx32 | kDxWide | kGuestPipe | kTailX);
    return flags;
}

}  // namespace deepep::megamoe::flexbal
