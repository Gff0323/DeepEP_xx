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
// Internal launch flag. Public transport masks use only the five stage bits.
constexpr uint32_t kW8A8UdmaTuning = 1U << 5;
constexpr uint32_t kTunedDispatchWindowRows = 24;
// Only the host launch policy can set these, never the public UDMA mask.
// The forward and backward descriptors are independent.
enum PipelineBit : uint32_t {
    kFlexProduce = 1U << 6, kFlexFix = 1U << 7, kFlexCombine = 1U << 8,
    kFlexFold = 1U << 9, kFlexShared = 1U << 10,
    kFlexGrad = 1U << 6, kFlexDx = 1U << 7, kFlexDp = 1U << 8, kFlexOwner = 1U << 9,
    kDiagInputs = 1U << 11, kDiagActivation = 1U << 12, kDiagPublish = 1U << 13
};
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
}  // namespace MegaMoeTransport
