// Diagnostic replay of the routed dW1 drain, experts 2..7 or 4..7 of P2 Small.
#define MegaMoeImpl MegaMoeW8A8TrainingImpl
#define MegaMoeTrainW8A8 MegaMoeW8A8Training
#define DEEPEP_MEGAMOE_W8A8_TRAINING 1
#define DEEPEP_MEGAMOE_TRAIN_ONLY 1
#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "kernel_operator.h"
#if defined(__NPU_DEVICE__)
#include "catlass_gmm/mega_moe_w8a8_catlass_backward.hpp"
namespace MegaMoeTrainW8A8 {
using namespace AscendC;
#include "reduce.hpp"
constexpr uint32_t H = 3584, K = 4096, ROUTED = 8 * H, INPUT = 9 * H, BYTES = 120U * 1024U;
__aicore__ inline void work(GM_ADDR z, GM_ADDR x, GM_ADDR sz, GM_ADDR sx, GM_ADDR out, GM_ADDR routes, GM_ADDR gate,
                            GM_ADDR y, GM_ADDR clocks, uint32_t mode, uint32_t delay)
{
    static_assert(MEM_EXPERTS == 4 || MEM_EXPERTS == 6);
    static_assert(2U * (H + INPUT) <= BYTES);
    uint64_t stamp[16]{};
    uint32_t id = GetBlockIdx();
    stamp[0] = GetSystemCycle();
    if constexpr (g_coreType == AscendC::AIC) {
        Catlass::Arch::Resource<Arch> res;
        KernelGemm gemm(res);
        stamp[1] = GetSystemCycle();
        for (uint32_t j = 0; j < MEM_EXPERTS; ++j) {
            auto params = MakeParams(z + j * H * K, x + j * H * K, sz + j * H * (K / 32), sx + j * H * (K / 32),
                                     out + j * H * H * 4U, H, H, K, K);
            // 196 tiles per expert. Carry its 4-tile remainder across the original expert indices.
            uint32_t job = (id + 32U - 4U * (8U - MEM_EXPERTS + j)) % 32U;
            gemm.RunWeightRange(params, job, false, true);
            stamp[j + (MEM_EXPERTS == 6 ? 9U : 2U)] = GetSystemCycle();
        }
        SetFlag<HardEvent::FIX_S>(7);
        WaitFlag<HardEvent::FIX_S>(7);
        stamp[6] = GetSystemCycle();
    } else {
        TPipe pipe;
        // full64 uses both AIVs per group. Other arms use only AIV0.
        const uint32_t lanes = mode == 31U ? 64U : 32U;
        const uint32_t first = lanes == 64U ? id : id / 2U;
        const bool active = mode && (lanes == 64U || id % 2U == 0U);
        GlobalTensor<bfloat16_t> src, sh, dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(routes));
        sh.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate));
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
        src.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        sh.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        // Supply deterministic resident rows to the VF and MTE3 controls.
        if (active && !(mode & 1U)) {
            for (uint32_t s = 0; s < 2; ++s) {
                LocalTensor<bfloat16_t> init{TPosition::VECIN, s * BYTES, INPUT + H};
                DataCopy(init, src[first * ROUTED], ROUTED);
                DataCopy(init[ROUTED], sh[first * H], H);
                DataCopy(init[INPUT], sh[first * H], H);
            }
            PipeBarrier<PIPE_ALL>();
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        auto issue = [&](uint32_t s, uint32_t t) __aicore__ {
            auto ev = s ? EVENT_ID1 : EVENT_ID0;
            LocalTensor<bfloat16_t> input{TPosition::VECIN, s * BYTES, INPUT};
            WaitFlag<HardEvent::V_MTE2>(ev);
            if (mode & 1U) {
                const uint32_t token = t;
                // n disjoint slices of the 56 KiB routed portion. This variant never sleeps
                // between tokens. MTE2_S drains this AIV's preceding reads only.
                uint32_t logPieces = (mode >> 16U) & 7U;
                uint32_t pieces = 1U << logPieces;
                uint32_t len = ROUTED >> logPieces;
                if (!logPieces) {
                    DataCopy(input, src[token * ROUTED], ROUTED);
                } else {
                    for (uint32_t p = 0; p < pieces; ++p) {
                        DataCopy(input[p * len], src[token * ROUTED + p * len], len);
                        if ((mode >> 19U) & 1U) {
                            SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
                            WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
                        }
                    }
                }
                DataCopy(input[ROUTED], sh[token * H], H);
            }
            SetFlag<HardEvent::MTE2_V>(ev);
        };
        if (active) {
            uint32_t off = (mode & (1U << 24)) ? 1200000U : delay;  // disjoint-placebo arm
            while (GetSystemCycle() - stamp[0] < off) {
            }
            stamp[1] = GetSystemCycle();
            uint32_t s = 0;
            issue(0, first);
            for (uint32_t t = first; t < K; t += lanes, s ^= 1) {
                if (t + lanes < K) issue(s ^ 1U, t + lanes);
                auto ev = s ? EVENT_ID1 : EVENT_ID0;
                LocalTensor<bfloat16_t> input{TPosition::VECIN, s * BYTES, INPUT};
                LocalTensor<bfloat16_t> output{TPosition::VECOUT, s * BYTES + 2U * INPUT, H};
                WaitFlag<HardEvent::MTE2_V>(ev);
                WaitFlag<HardEvent::MTE3_V>(ev);
                if (mode & 2U) {
                    auto* inPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr());
                    auto* outPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(output.GetPhyAddr());
                    __VEC_SCOPE__
                    {
                        ReduceSharedDxToken<true>(outPtr, inPtr, H, 8U);
                    }
                }
                SetFlag<HardEvent::V_MTE2>(ev);
                SetFlag<HardEvent::V_MTE3>(ev);
                WaitFlag<HardEvent::V_MTE3>(ev);
                if (mode & 4U) {
                    DataCopy(dst[t * H], output, H);
                }
                SetFlag<HardEvent::MTE3_V>(ev);
            }
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
        stamp[6] = GetSystemCycle();
    }
    stamp[7] = mode;
    stamp[8] = id;
    auto* base = reinterpret_cast<__gm__ uint64_t*>(clocks) + 16U * (id + (g_coreType == AscendC::AIC ? 0U : 32U));
#pragma unroll
    for (uint32_t t = 0; t < 15; ++t) WriteGmByPassDCache(base + t, stamp[t]);
}
}  // namespace MegaMoeTrainW8A8
#endif
__schedmode__(1) __global__
    __mix__(1, 2) void MemUp(GM_ADDR z, GM_ADDR x, GM_ADDR sz, GM_ADDR sx, GM_ADDR out, GM_ADDR src, GM_ADDR sh,
                             GM_ADDR y, GM_ADDR clk, uint32_t mode, uint32_t delay)
{
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    MegaMoeTrainW8A8::work(z, x, sz, sx, out, src, sh, y, clk, mode, delay);
#endif
}
extern "C" __attribute__((visibility("default"))) int expert_count()
{
    return MEM_EXPERTS;
}

extern "C" __attribute__((visibility("default"))) int run_mem(void* s, uint8_t* z, uint8_t* x, uint8_t* sz, uint8_t* sx,
                                                              uint8_t* o, uint8_t* r, uint8_t* h, uint8_t* y,
                                                              uint8_t* c, uint32_t mode, uint32_t delay)
{
    MemUp<<<32, 240U * 1024U, s>>>(z, x, sz, sx, o, r, h, y, c, mode, delay);
    return 0;
}
