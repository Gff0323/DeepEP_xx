// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

// Only the fused W8A8 entry points have the matching launch checks. Keep
// ordinary training, inference and the CPU scheduling fixtures unchanged.
#if defined(DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY) && DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
namespace MegaMoeFlexTrain {
constexpr bool kOnly = true;
}
// Share large stage bodies across callers. UB, queue cursors, and event
// ownership remain in the calling pipeline. Never outline the VF itself.
#define DEEPEP_MEGAMOE_FLEX_STAGE __attribute__((noinline))
#else
namespace MegaMoeFlexTrain {
constexpr bool kOnly = false;
}
#define DEEPEP_MEGAMOE_FLEX_STAGE
#endif

namespace MegaMoeFlexTrain {
// Host launch checks cover both routed and shared gradient planes. Their
// stride/transpose choices are independent of the stored element type.
template <class Params>
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr bool Fp32WeightGrad(const Params& args)
{
    return !kOnly && args.fp32WeightGrad;
}

template <class Params>
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr bool Fp32Topk(const Params& args)
{
    return !kOnly && args.topkWeightType;
}
}  // namespace MegaMoeFlexTrain
