// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdint>

namespace MegaMoeTransport {
enum Stage : uint32_t {
    ForwardDispatch = 1U,
    ForwardCombine = 2U,
    BackwardRedispatch = 4U,
    BackwardDispatch = 8U,
    BackwardCombine = 16U
};
#ifdef DEEPEP_MEGAMOE_UDMA
constexpr uint32_t kTrainingDefault = ForwardDispatch | ForwardCombine | BackwardRedispatch |
                                     BackwardDispatch | BackwardCombine;
#else
constexpr uint32_t kTrainingDefault = 0;
#endif
constexpr uint32_t kBF16Default = kTrainingDefault;
constexpr uint32_t kW8A8Default = kTrainingDefault;
// Internal launch flags. Public transport masks use only the five stage bits.
constexpr uint32_t kW8A8UdmaTuning = 1U << 5;
constexpr uint32_t kW8A8PhasedDispatch = 1U << 6;
constexpr uint32_t kW8A8UdmaSchedule = 1U << 7;
constexpr uint32_t kLegacyDispatchWindowRows = 24U;
constexpr uint32_t kMaxDispatchRows = 128U;
// Only the host launch policy can set these, never the public UDMA mask.
// The forward and backward descriptors are independent.
constexpr uint32_t kFlexShift = 8U;
enum PipelineBit : uint32_t {
    kFlexProduce = 1U << 8, kFlexFix = 1U << 9, kFlexCombine = 1U << 10,
    kFlexFold = 1U << 11, kFlexShared = 1U << 12,
    kFlexGrad = 1U << 8, kFlexDx = 1U << 9, kFlexDp = 1U << 10, kFlexOwner = 1U << 11,
    kDiagInputs = 1U << 13, kDiagActivation = 1U << 14, kDiagPublish = 1U << 15
};
static_assert((kW8A8PhasedDispatch | kW8A8UdmaSchedule | kW8A8UdmaTuning | 31U) < (1U << kFlexShift));
static_assert(kFlexProduce == (1U << kFlexShift) && kFlexGrad == kFlexProduce);
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr bool PipelineEnabled(uint32_t stages, uint32_t feature)
{
    return (stages & feature) != 0;
}
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr uint32_t W8A8StageMask(uint32_t stages)
{
    return stages & 31U;
}

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseW8A8UdmaTuning(uint32_t stages)
{
    return (stages & kW8A8UdmaTuning) != 0;
}

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseW8A8UdmaSchedule(uint32_t stages)
{
    return UseW8A8UdmaTuning(stages) && (stages & kW8A8UdmaSchedule);
}

// Only the source assignment changes. Swapping quartets within each eight-rank
// host preserves the low two bits used for the 24:8 plane split. The physical
// worker still owns the QP, completions and ready publication.
template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
uint32_t W8A8GetSourceWorker(const T& a, uint32_t worker, uint32_t workers, bool peerwise)
{
    const bool swap = peerwise && a.world == 32U && workers == a.world && a.ranksPerNode == 8U &&
                      !a.dispatchQpPlan && UseW8A8UdmaSchedule(a.udmaStages) &&
                      (a.udmaStages & kW8A8Default) == kW8A8Default;
    return swap ? (worker ^ 4U) : worker;
}

template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseTunedDispatchWindow(const T& t)
{
    return t.topkWeightsPrefetch && (t.udmaStages & ForwardDispatch) &&
           UseW8A8UdmaTuning(t.udmaStages);
}

// A naturally wide plan is still fixed-width. Only the training launch can opt in.
template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UsePhasedDispatch(const T& t)
{
    return UseW8A8UdmaSchedule(t.udmaStages) && (t.udmaStages & kW8A8PhasedDispatch) && t.mGroupsPerWave >= 4U &&
           t.scratchWaveSlots == 0U && UseTunedDispatchWindow(t);
}

// Host staging, receive ring and turn share one upper bound, including both edge Waves.
template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
uint32_t TunedDispatchWindowRows(const T& t)
{
    if (!UseW8A8UdmaSchedule(t.udmaStages)) return kLegacyDispatchWindowRows;
    if (UsePhasedDispatch(t)) {
        return (t.mGroupsPerWave * 256U + t.aicNum - 1U) / t.aicNum;
    }
    return t.mGroupsPerWave == 8U ? 64U : 48U;
}
}  // namespace MegaMoeTransport
