// Copyright (c) 2026, Lu Lu
#pragma once
#include "common/mega_moe_shared_bf16_args.hpp"
#include "common/mega_moe_utils.hpp"
#include "timer/ascend_timer_device.hpp"
#include "catlass_gmm/mega_moe_bf16_catlass_impl.hpp"

namespace MegaMoeSharedBF16 {
using namespace AscendC;
using MegaMoeImpl::SharedBF16Args;
using Row = Catlass::layout::RowMajor;
using Col = Catlass::layout::ColumnMajor;
using Arch = Catlass::Arch::Ascend950;
using Policy = MegaMoeBF16ForwardCatlassImpl::DispatchPolicy;
using L1 = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<256>>;
using L0 = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<64>>;
using Swizzle = Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

static constexpr Reg::DivSpecificMode kDivMode{Reg::MaskMergeMode::ZEROING, true};

static constexpr Reg::CastTrait toFloat{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                        RoundMode::UNKNOWN};
static constexpr Reg::CastTrait toBF{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                     RoundMode::CAST_RINT};

template <class LA, class LB>
struct Copy : Catlass::Gemm::Tile::PackedTileCopyTla<Arch, bfloat16_t, LA, bfloat16_t, LB, bfloat16_t, Row, void> {
    using Base = Catlass::Gemm::Tile::PackedTileCopyTla<Arch, bfloat16_t, LA, bfloat16_t, LB, bfloat16_t, Row, void>;
    template <class C>
    using CopyL0CToDst = Catlass::Gemm::Tile::CopyL0CToGmTla<Arch, typename Base::TensorL0C, C,
                                                             Catlass::Gemm::Tile::ScaleGranularity::NO_QUANT, false>;
};

__aicore__ inline GlobalTensor<bfloat16_t> Plane(uint64_t address)
{
    GlobalTensor<bfloat16_t> result;
    result.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(address));
    result.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    return result;
}

template <class LA, class LB>
__aicore__ inline void Matmul(Catlass::Arch::Resource<Arch>& resource, uint64_t left, uint64_t right, uint64_t out,
                              uint32_t m, uint32_t n, uint32_t k)
{
    using MM =
        Catlass::Gemm::Block::BlockMmadTla<Policy, L1, L0, bfloat16_t, bfloat16_t, bfloat16_t, void, Copy<LA, LB>>;
    MM mm(resource);
    auto a = tla::MakeTensor(Plane(left), tla::MakeLayout<bfloat16_t, LA>(m, k), Catlass::Arch::PositionGM{});
    auto b = tla::MakeTensor(Plane(right), tla::MakeLayout<bfloat16_t, LB>(k, n), Catlass::Arch::PositionGM{});
    auto c = tla::MakeTensor(Plane(out), tla::MakeLayout<bfloat16_t, Row>(m, n), Catlass::Arch::PositionGM{});
    Swizzle scheduler({m, n, k}, Catlass::MakeCoord(128U, 256U));
    for (uint32_t job = GetBlockIdx(); job < scheduler.GetCoreLoops(); job += GetBlockNum()) {
        auto coord = scheduler.GetBlockCoord(job);
        auto shape = scheduler.GetActualBlockShape(coord);
        const uint32_t i = coord.m() * 128U, j = coord.n() * 256U;
        auto aa = tla::GetTile(a, tla::MakeCoord(i, 0U), tla::MakeShape(shape.m(), shape.k()));
        auto bb = tla::GetTile(b, tla::MakeCoord(0U, j), tla::MakeShape(shape.k(), shape.n()));
        auto cc = tla::GetTile(c, tla::MakeCoord(i, j), tla::MakeShape(shape.m(), shape.n()));
        mm(aa, bb, cc, shape);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void Projections(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource)
{
    for (uint32_t i = 0; i < 2; ++i) {
        Matmul<Row, Col>(resource, s.x, s.w1 + uint64_t(i) * s.f * s.h * 2, s.gateUp + uint64_t(i) * s.m * s.f * 2, s.m,
                         s.f, s.h);
    }
}

__aicore__ inline void Fence()
{
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
}

// Local MLP weights are unscaled BF16. Match the framework's FP32 activation and inclusive clamp gradient.
template <bool Backward>
__aicore__ inline void Activation(const SharedBF16Args& s, uint32_t worker = GetBlockIdx(),
                                  uint32_t workers = 2 * GetBlockNum(), uint64_t end = UINT64_MAX)
{
    constexpr uint32_t block = 1024;
    const uint64_t size = uint64_t(s.m) * s.f;
    LocalTensor<bfloat16_t> gate{TPosition::VECIN, 0, block}, up{TPosition::VECIN, 2048, block},
        grad{TPosition::VECIN, 4096, block}, act{TPosition::VECOUT, 6144, block}, dg{TPosition::VECOUT, 8192, block},
        du{TPosition::VECOUT, 10240, block};
    auto g = reinterpret_cast<__ubuf__ bfloat16_t*>(gate.GetPhyAddr());
    auto u = reinterpret_cast<__ubuf__ bfloat16_t*>(up.GetPhyAddr());
    auto dy = reinterpret_cast<__ubuf__ bfloat16_t*>(grad.GetPhyAddr());
    auto z = reinterpret_cast<__ubuf__ bfloat16_t*>(act.GetPhyAddr());
    auto dzg = reinterpret_cast<__ubuf__ bfloat16_t*>(dg.GetPhyAddr());
    auto dzu = reinterpret_cast<__ubuf__ bfloat16_t*>(du.GetPhyAddr());
    const float bound = s.limit > 0 ? s.limit : 0x1.fffffep127f;
    const bool clipped = s.limit > 0;
    for (uint64_t i = uint64_t(worker) * block; i < size && i < end; i += uint64_t(workers) * block) {
        const uint32_t count = size - i < block ? size - i : block;
        const uint16_t vectors = count / 64;  // F is an aligned BF16 GEMM width.
        MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
        MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_V, EVENT_ID0>();
        DataCopy(gate, Plane(s.gateUp)[i], count);
        DataCopy(up, Plane(s.gateUp)[size + i], count);
        if constexpr (Backward) DataCopy(grad, Plane(s.dh)[i], count);
        MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
        __VEC_SCOPE__
        {
            for (uint16_t j = 0; j < vectors; ++j) {
                const uint32_t off = j * 64U;
                auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                Reg::RegTensor<bfloat16_t> tmp;
                Reg::RegTensor<float> rawG, rawU, gf, uf, one, zero, hi, lo, sig, silu, t, dh, gradG, gradU;
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, g + off);
                Reg::Cast<float, bfloat16_t, toFloat>(rawG, tmp, mask);
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, u + off);
                Reg::Cast<float, bfloat16_t, toFloat>(rawU, tmp, mask);
                Reg::Duplicate(hi, bound, mask);
                Reg::Duplicate(lo, -bound, mask);
                Reg::Duplicate(one, 1.0f, mask);
                Reg::Min(gf, rawG, hi, mask);
                Reg::Min(uf, rawU, hi, mask);
                Reg::Max(uf, uf, lo, mask);
                Reg::Muls(t, gf, -1.0f, mask);
                Reg::Exp(t, t, mask);
                Reg::Adds(t, t, 1.0f, mask);
                if (clipped) {
                    Reg::Adds(uf, uf, 0.0f, mask);
                    if constexpr (Backward) Reg::Div(sig, one, t, mask);
                    Reg::Div(silu, gf, t, mask);
                } else {
                    if constexpr (Backward) Reg::Div<float, &kDivMode>(sig, one, t, mask);
                    Reg::Div<float, &kDivMode>(silu, gf, t, mask);
                }
                Reg::Mul(t, silu, uf, mask);
                Reg::Cast<bfloat16_t, float, toBF>(tmp, t, mask);
                Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(z + off, tmp, mask);
                if constexpr (Backward) {
                    Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, dy + off);
                    Reg::Cast<float, bfloat16_t, toFloat>(dh, tmp, mask);
                    Reg::Sub(t, one, sig, mask);
                    Reg::Mul(t, t, gf, mask);
                    Reg::Adds(t, t, 1.0f, mask);
                    if (clipped) {
                        // Match ClippedSwigluGrad's FP32 products before the BF16 projection gradient.
                        Reg::Mul(gradU, dh, gf, mask);
                        Reg::Mul(gradU, gradU, sig, mask);
                        Reg::Mul(gradG, t, sig, mask);
                        Reg::Mul(gradG, gradG, uf, mask);
                        Reg::Mul(gradG, gradG, dh, mask);
                    } else {
                        Reg::Mul(gradU, dh, silu, mask);
                        Reg::Mul(gradG, dh, uf, mask);
                        Reg::Mul(gradG, gradG, sig, mask);
                        Reg::Mul(gradG, gradG, t, mask);
                    }
                    Reg::MaskReg active;
                    Reg::Duplicate(zero, 0.0f, mask);
                    Reg::Compare<float, CMPMODE::LE>(active, rawG, hi, mask);
                    Reg::Select(gradG, gradG, zero, active);
                    Reg::Compare<float, CMPMODE::LE>(active, rawU, hi, mask);
                    Reg::Select(gradU, gradU, zero, active);
                    Reg::Compare<float, CMPMODE::GE>(active, rawU, lo, mask);
                    Reg::Select(gradU, gradU, zero, active);
                    Reg::Cast<bfloat16_t, float, toBF>(tmp, gradG, mask);
                    Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dzg + off, tmp, mask);
                    Reg::Cast<bfloat16_t, float, toBF>(tmp, gradU, mask);
                    Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dzu + off, tmp, mask);
                }
            }
        }
        MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
        if constexpr (!Backward) {
            DataCopy(Plane(s.activation)[i], act, count);
        }
        if constexpr (Backward) {
            DataCopy(Plane(s.activation)[i], act, count);
            DataCopy(Plane(s.dz)[i], dg, count);
            DataCopy(Plane(s.dz)[size + i], du, count);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// Each lane publishes one cache line after its GM writes finish. AIV1 can
// enter the routed wave while AIC and AIV0 finish the shared MLP.
enum class ForwardFlag : uint32_t { Routes, GateUp, Activation };

__aicore__ inline GM_ADDR Flag(const SharedBF16Args& s, ForwardFlag stage)
{
    return reinterpret_cast<GM_ADDR>(s.forwardFlags) +
           uint32_t(stage) * GetBlockNum() * MegaMoeImpl::INT_CACHELINE * sizeof(int32_t);
}

__aicore__ inline void Signal(const SharedBF16Args& s, ForwardFlag stage, uint32_t worker)
{
    PipeBarrier<PIPE_ALL>();
    auto* flags = reinterpret_cast<__gm__ int32_t*>(Flag(s, stage));
    WriteGmByPassDCache(flags + worker * MegaMoeImpl::INT_CACHELINE, 1);
}

__aicore__ inline void Wait(const SharedBF16Args& s, ForwardFlag stage)
{
    MegaMoeImpl::WaitForAllCoreFlags(Flag(s, stage), GetBlockNum());
}

__aicore__ inline void ForwardGateUp(const SharedBF16Args& s, MegaMoeTrainTimerDevice* capture)
{
    MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_SHARED_GATE_UP, true);
    Catlass::Arch::Resource<Arch> resource;
    Projections(s, resource);
    Signal(s, ForwardFlag::GateUp, GetBlockIdx());
}

__aicore__ inline void ForwardActivation(const SharedBF16Args& s, uint32_t worker, MegaMoeTrainTimerDevice* capture)
{
    if (!s.plannerStatus) {
        MegaMoeTrainTimerFixedScope wait(capture, MegaMoeTrainTimer::AIV_SHARED_GATE_WAIT);
        Wait(s, ForwardFlag::GateUp);
    }
    MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIV_SHARED_SWIGLU);
    Activation<false>(s, worker, GetBlockNum());
    Signal(s, ForwardFlag::Activation, worker);
}

__aicore__ inline void ForwardDown(const SharedBF16Args& s, MegaMoeTrainTimerDevice* capture)
{
    {
        MegaMoeTrainTimerFixedScope wait(capture, MegaMoeTrainTimer::AIC_SHARED_ACTIVATION_WAIT, true);
        Wait(s, ForwardFlag::Activation);
    }
    MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_SHARED_DOWN, true);
    Catlass::Arch::Resource<Arch> resource;
    Matmul<Row, Col>(resource, s.activation, s.w2, s.output, s.m, s.h, s.f);
}

__aicore__ inline void BackwardInputs(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource)
{
    if (s.recompute) Projections(s, resource);
    Matmul<Row, Row>(resource, s.dy, s.w2, s.dh, s.m, s.f, s.h);
}

__aicore__ inline void BackwardGradients(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource)
{
    Matmul<Col, Row>(resource, s.dy, s.activation, s.dw2, s.h, s.f, s.m);
    for (uint32_t i = 0; i < 2; ++i) {
        uint64_t dz = s.dz + uint64_t(i) * s.m * s.f * 2;
        uint64_t wOffset = uint64_t(i) * s.f * s.h * 2;
        Matmul<Col, Row>(resource, dz, s.x, s.dw1 + wOffset, s.f, s.h, s.m);
        Matmul<Row, Row>(resource, dz, s.w1 + wOffset, i ? s.dxUp : s.dxGate, s.m, s.h, s.f);
    }
}
template <class Publish, class Fetch>
__aicore__ inline void Backward(const SharedBF16Args& s, MegaMoeTrainTimerDevice* capture, Publish publish, Fetch fetch)
{
    if constexpr (g_coreType == AIC) {
        MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_INPUTS, true);
        Catlass::Arch::Resource<Arch> resource;
        BackwardInputs(s, resource);
    } else {
        publish();
    }
    Fence();
    if constexpr (g_coreType == AIV) {
        MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIV_BW_SHARED_SWIGLU);
        Activation<true>(s);
    }
    Fence();
    if constexpr (g_coreType == AIC) {
        MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_GRADS, true);
        Catlass::Arch::Resource<Arch> resource;
        BackwardGradients(s, resource);
    } else {
        fetch();
    }
    Fence();
}

template <bool Backward>
__aicore__ inline void AddToRouted(const SharedBF16Args& s, GM_ADDR routed, MegaMoeTrainTimerDevice* capture)
{
    Fence();
    if constexpr (g_coreType == AIV) {
        MegaMoeTrainTimerFixedScope timer(capture, Backward ? MegaMoeTrainTimer::AIV_BW_SHARED_ADD
                                                            : MegaMoeTrainTimer::AIV_SHARED_ADD);
        constexpr uint32_t width = 4096;
        LocalTensor<bfloat16_t> a{TPosition::VECIN, 0, width}, b{TPosition::VECIN, 8192, width};
        LocalTensor<float> sum{TPosition::VECCALC, 16384, width}, tmp{TPosition::VECCALC, 32768, width};
        auto y = Plane(reinterpret_cast<uint64_t>(routed));
        const uint64_t size = uint64_t(s.m) * s.h;
        for (uint64_t i = uint64_t(GetBlockIdx()) * width; i < size; i += uint64_t(2 * GetBlockNum()) * width) {
            const uint32_t n = size - i < width ? size - i : width;
            DataCopy(a, Plane(Backward ? s.dxGate : s.output)[i], n);
            if constexpr (Backward) DataCopy(b, Plane(s.dxUp)[i], n);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            Cast(sum, a, RoundMode::CAST_NONE, n);
            if constexpr (Backward) {
                Cast(tmp, b, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                Add(sum, sum, tmp, n);
                PipeBarrier<PIPE_V>();
                Cast(a, sum, RoundMode::CAST_RINT, n);
                PipeBarrier<PIPE_V>();
                Cast(sum, a, RoundMode::CAST_NONE, n);
                MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
            }
            DataCopy(b, y[i], n);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            Cast(tmp, b, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Add(sum, tmp, sum, n);
            PipeBarrier<PIPE_V>();
            Cast(a, sum, RoundMode::CAST_RINT, n);
            MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
            DataCopy(y[i], a, n);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_MTE2, EVENT_ID0>();
        }
    }
}
}  // namespace MegaMoeSharedBF16
