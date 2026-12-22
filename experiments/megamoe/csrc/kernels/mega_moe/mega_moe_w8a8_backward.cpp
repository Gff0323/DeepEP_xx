// Copyright (c) 2026, Lu Lu

#define MegaMoeImpl MegaMoeW8A8TrainingImpl
#define MegaMoeTrainW8A8 MegaMoeW8A8Training
#define DEEPEP_MEGAMOE_W8A8_TRAINING 1
// Select MoonEP/CANN-aligned MXFP8 and SwiGLU precision for this training entry.
#define DEEPEP_MEGAMOE_W8A8_MOONEP_PRECISION 1

#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "kernel_operator.h"
#include "kernel_launch.hpp"
#include "common/mega_moe_w8a8_backward_params.hpp"
#include "common/mega_moe_w8a8_saved_layout.hpp"

#if defined(__NPU_DEVICE__)
#include "shmem.h"
#include "mega_moe_w8a8_backward.hpp"
#endif

// W8A8Variants.cmake binds the kernel name and template arguments for each object.
namespace {
constexpr bool kRecompute = DEEPEP_W8A8_BWD_RECOMPUTE;
constexpr bool kFlexbal = DEEPEP_W8A8_BWD_FLEXBAL;
}  // namespace

__schedmode__(1) __global__
    __mix__(1, 2) void DEEPEP_W8A8_BWD_KERNEL(MegaMoeTrainW8A8::TrainParams params, uint64_t ffts, GM_ADDR timerAddr)
{
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    util_set_ffts_config(ffts);
    MegaMoeTrainTimerDevice timer;
    timer.Init(timerAddr);
    timer.Start(MegaMoeTrainTimer::KERNEL_TIMING);
    auto* capture = timer.Enabled() ? &timer : nullptr;
    if constexpr (g_coreType == AscendC::AIV) {
        AscendC::TPipe pipe;
        MegaMoeTrainW8A8::FusedTrain(params, capture).Backward<kRecompute, kFlexbal>();
    } else {
        Catlass::Arch::Resource<MegaMoeTrainW8A8::Arch> resource;
        MegaMoeTrainW8A8::FusedTrain(params, capture, &resource)
            .Backward<kRecompute, kFlexbal>();
    }
    timer.End(MegaMoeTrainTimer::KERNEL_TIMING);
    timer.FlushDynamicCounts();
#endif
}

extern "C" decltype(mega_moe_w8a8_backward_do) mega_moe_w8a8_backward_flexbal_do;
extern "C" decltype(mega_moe_w8a8_backward_do) mega_moe_w8a8_backward_recompute_do;
extern "C" decltype(mega_moe_w8a8_backward_do) mega_moe_w8a8_backward_recompute_flexbal_do;

extern "C" __attribute__((visibility("default"))) void DEEPEP_W8A8_BWD_ENTRY(
    uint32_t blocks, uint32_t ub_bytes, void* stream, const MegaMoeTrainW8A8::TrainParams* params, uint64_t ffts,
    uint8_t* timer)
{
    // Only the primary entry dispatches. Each selected variant launches exactly one kernel.
    if constexpr (!kRecompute && !kFlexbal) {
        const bool recompute = params->saveMode == MegaMoeTrainW8A8::kSaveNone;
        const bool flexbal = params->balanceMap != 0ULL;
        if (recompute && flexbal) {
            return mega_moe_w8a8_backward_recompute_flexbal_do(blocks, ub_bytes, stream, params, ffts, timer);
        }
        if (recompute) {
            return mega_moe_w8a8_backward_recompute_do(blocks, ub_bytes, stream, params, ffts, timer);
        }
        if (flexbal) {
            return mega_moe_w8a8_backward_flexbal_do(blocks, ub_bytes, stream, params, ffts, timer);
        }
    }
    DEEPEP_W8A8_BWD_KERNEL<<<blocks, ub_bytes, stream>>>(*params, ffts, timer);
}
