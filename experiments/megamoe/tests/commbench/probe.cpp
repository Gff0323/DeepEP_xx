// Standalone SHMEM replay. The host test builds this same loop with a recording transport.
#ifndef BENCH_HOST_TEST
#include "kernel_operator.h"
#include "shmem.h"
using namespace AscendC;
#endif

namespace {
constexpr uint32_t kLanes = 32;
constexpr uint32_t kWords = 14;
constexpr uint32_t kScratch = 64 * 64;
constexpr uint32_t kUnpack = 64 * 1024;
constexpr uint32_t kSlots = 6;
constexpr uint32_t kH = 3584, kScale = 112, kAligned = 3712, kForward = 3744;
static_assert(kSlots * (kForward + 256U) <= kUnpack);
using Table = __gm__ uint32_t*;

template <bool Put, class Mode>
__aicore__ inline void issue(GM_ADDR local, GM_ADDR remote, __ubuf__ uint8_t* scratch, uint32_t bytes, uint32_t peer,
                             uint32_t qp, Mode mode)
{
    if constexpr (Put) {
        aclshmemx_udma_qp_put_nbi<uint8_t>(remote, local, scratch, bytes, peer, qp, EVENT_ID0, mode);
    } else {
        aclshmemx_udma_qp_get_nbi<uint8_t>(local, remote, scratch, bytes, peer, qp, EVENT_ID0, mode);
    }
}

template <bool Put>
__aicore__ inline void transfer(GM_ADDR sym, GM_ADDR local, Table op, Table indices, __ubuf__ uint8_t* scratch)
{
    const uint32_t width = op[5], scale = op[6], batch = op[8], qp = op[9], peer = op[10];
    const uint32_t first = op[11], end = first + op[12];
#ifdef BENCH_HOST_TEST
    first_row = first;
    count_rows = op[12];
#endif
    const uint32_t step = scale ? batch / 2U : batch;
    GM_ADDR l = local + op[0];
    GM_ADDR r = sym + op[1];
    const uint64_t ls = uint64_t(op[3]) * width, rs = uint64_t(op[4]) * width;
    Table ids = indices + op[2];
    for (uint32_t i = first; i < end;) {
        const uint32_t stop = i + step < end ? i + step : end;
        aclshmemx_submit_state_t state{};
        for (; i < stop; ++i) {
            const uint32_t remote = ids[i];
            GM_ADDR a = l + uint64_t(i) * width;
            GM_ADDR b = r + uint64_t(remote) * width;
            if (scale) {
                issue<Put>(a, b, scratch, width, peer, qp, aclshmemx_defer_t(state));
                a = l + ls + uint64_t(i) * scale;
                b = r + rs + uint64_t(remote) * scale;
            }
            if (i + 1U == stop) {
                issue<Put>(a, b, scratch, scale ? scale : width, peer, qp, aclshmemx_submit_t(state));
            } else {
                issue<Put>(a, b, scratch, scale ? scale : width, peer, qp, aclshmemx_defer_t(state));
            }
        }
    }
}
#ifndef BENCH_HOST_TEST
// Read interleaved MX rows after quiet. Each of the two MTE2 gathers uses
// byte strides in GM; MTE3 strips the per-row UB padding on 112-byte scales.
__aicore__ inline void unpackRows(GM_ADDR base, Table op, LocalTensor<uint8_t> buffer)
{
    const uint32_t stride = op[5], scale = stride / 33U, h = stride - scale;
    const uint32_t rows = op[3], end = op[11] + op[13];
    GlobalTensor<uint8_t> packed, data, scales;
    packed.SetGlobalBuffer(base);
    data.SetGlobalBuffer(base + uint64_t(rows) * stride);
    scales.SetGlobalBuffer(base + uint64_t(rows) * (stride + h));
    SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
    for (uint32_t first = op[11]; first < end; first += 8U) {
        const auto n = static_cast<uint16_t>(end - first > 8U ? 8U : end - first);
        const uint64_t pos = uint64_t(first) * stride;
        const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(buffer, packed[pos], DataCopyExtParams{n, h, scale, 0, 0}, pad);
        DataCopyPad(buffer[8U * h], packed[pos + h], DataCopyExtParams{n, scale, h, 0, 0}, pad);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
        DataCopyPad(data[uint64_t(first) * h], buffer, DataCopyExtParams{n, h, 0, 0, 0});
        DataCopyPad(scales[uint64_t(first) * scale], buffer[8U * h], DataCopyExtParams{n, scale, 0, 0, 0});
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    }
}

// Aligned packet replay only. One completed GET segment per call. Keep the
// packet GM intact for verification and use independent data/metadata/scale planes.
template <bool Forward>
__aicore__ inline void pipeRows(GM_ADDR base, Table op, Table ids, LocalTensor<uint8_t> ub, bool& initialized)
{
    constexpr uint32_t stride = Forward ? kForward : kAligned;
    const uint32_t rows = op[3], first = op[11], count = op[13];
    GlobalTensor<uint8_t> packets, data, scales;
    GlobalTensor<uint32_t> records;
    packets.SetGlobalBuffer(base);
    packets.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    data.SetGlobalBuffer(base + uint64_t(rows) * stride);
    auto* afterData = base + uint64_t(rows) * (stride + kH);
    scales.SetGlobalBuffer(afterData + uint64_t(rows) * (Forward ? 256U : 0U));
    auto meta = ub[kSlots * stride].template ReinterpretCast<uint32_t>();
    if constexpr (Forward) {
        records.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(afterData));
        if (!initialized) {
            Duplicate(meta, 0xA5A5A5A5U, kSlots * 64U);
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
            initialized = true;
        }
    }
    SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
    // Event 0 belongs to SHMEM. Read row i before retiring i-1. Slot 1..6
    // cannot be overwritten while MTE3 is still consuming data or metadata.
    for (uint32_t i = 0; i <= count; ++i) {
        if (i != count) {
            const uint32_t slot = i % kSlots;
            const auto event = static_cast<TEventID>(slot + 1U);
            if (i >= kSlots) WaitFlag<HardEvent::MTE3_MTE2>(event);
            DataCopy(ub[slot * stride], packets[uint64_t(first + i) * stride], stride);
            SetFlag<HardEvent::MTE2_MTE3>(event);
            if constexpr (Forward) {
                if (i >= kSlots) WaitFlag<HardEvent::MTE3_S>(event);
                const uint32_t route = ids[op[2] + first + i];
                auto m = meta[slot * 64U];
                m.SetValue(0, op[10]);
                m.SetValue(1, route / 8U);
                m.SetValue(2, route % 8U);
                SetFlag<HardEvent::MTE2_S>(event);
            }
        }
        if (i == 0U) continue;
        const uint32_t slot = (i - 1U) % kSlots;
        const auto event = static_cast<TEventID>(slot + 1U);
        const uint64_t row = first + i - 1U;
        auto packet = ub[slot * stride];
        WaitFlag<HardEvent::MTE2_MTE3>(event);
        if constexpr (Forward) {
            WaitFlag<HardEvent::MTE2_S>(event);
            auto m = meta[slot * 64U];
            auto weights = packet[kAligned].template ReinterpretCast<uint32_t>();
            m.SetValue(3, weights.GetValue(m.GetValue(2)));
            SetFlag<HardEvent::S_MTE3>(event);
        }
        DataCopy(data[row * kH], packet, kH);
        DataCopyPad(scales[row * kScale], packet[kH], DataCopyExtParams{1, kScale, 0, 0, 0});
        if constexpr (Forward) {
            WaitFlag<HardEvent::S_MTE3>(event);
            DataCopy(records[row * 64U], meta[slot * 64U], 64U);
            SetFlag<HardEvent::MTE3_S>(event);
        }
        SetFlag<HardEvent::MTE3_MTE2>(event);
    }
    for (uint32_t j = 0; j < kSlots && j < count; ++j) {
        const auto event = static_cast<TEventID>(j + 1U);
        WaitFlag<HardEvent::MTE3_MTE2>(event);
        if constexpr (Forward) WaitFlag<HardEvent::MTE3_S>(event);
    }
}
#endif
}  // namespace

extern "C" __global__ __vector__ void route_bench(GM_ADDR sym, GM_ADDR local, GM_ADDR bounds, GM_ADDR ops, GM_ADDR rows,
                                                  uint32_t cyclesPerUs)
{
    const uint32_t lane = GetBlockIdx();
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, kScratch + kUnpack);
    auto scratch = reinterpret_cast<__ubuf__ uint8_t*>(buf.Get<uint8_t>().GetPhyAddr());
    auto range = reinterpret_cast<Table>(bounds);
    const uint32_t end = range[lane + 1U];
    const uint64_t start = GetSystemCycle();
    bool initialized = false;
    for (uint32_t i = range[lane]; i < end; ++i) {
        Table op = reinterpret_cast<Table>(ops) + uint64_t(i) * kWords;
        if (op[12] == 0U) {
            aclshmemx_udma_qp_quiet(op[10], op[9]);
            if (op[7] == 2U) {
#ifdef BENCH_HOST_TEST
                check_unpack(local, op);
#else
                unpackRows(local, op, buf.Get<uint8_t>()[kScratch]);
#endif
            } else if (op[7] == 3U) {
#ifdef BENCH_HOST_TEST
                check_pipe(local, op, reinterpret_cast<Table>(rows));
#else
                auto ub = buf.Get<uint8_t>()[kScratch];
                if (op[5] == kForward)
                    pipeRows<true>(local, op, reinterpret_cast<Table>(rows), ub, initialized);
                else
                    pipeRows<false>(local, op, reinterpret_cast<Table>(rows), ub, initialized);
#endif
            }
            continue;
        }
        if (op[13]) {
            const uint64_t ticks = uint64_t(op[13]) * cyclesPerUs / 1000U;
            while (uint64_t(GetSystemCycle()) - start < ticks) {
            }
        }
        if (op[7])
            transfer<true>(sym, local, op, reinterpret_cast<Table>(rows), scratch);
        else
            transfer<false>(sym, local, op, reinterpret_cast<Table>(rows), scratch);
    }
}

#ifndef BENCH_HOST_TEST
extern "C" int commbench_pipe_abi()
{
    return 1;
}

extern "C" int commbench_mx_abi()
{
    return 1;
}

extern "C" int launch_commbench(void* stream, uint8_t* sym, uint8_t* local, uint8_t* bounds, uint8_t* ops,
                                uint8_t* rows, uint32_t cyclesPerUs)
{
    if (!stream || !sym || !local || !bounds || !ops || !rows || !cyclesPerUs) return -1;
    route_bench<<<kLanes, nullptr, stream>>>(sym, local, bounds, ops, rows, cyclesPerUs);
    return 0;
}
#endif
