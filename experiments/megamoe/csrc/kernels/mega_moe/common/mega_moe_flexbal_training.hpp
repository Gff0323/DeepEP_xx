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
