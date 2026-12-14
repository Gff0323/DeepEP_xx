// Standalone SHMEM replay. The host test builds this same loop with a recording transport.
#ifndef BENCH_HOST_TEST
#include "kernel_operator.h"
#include "shmem.h"
using namespace AscendC;
#endif

namespace {
constexpr uint32_t kLanes = 32;
constexpr uint32_t kWords = 14;
constexpr uint32_t kScratch = 32 * 64;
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
}  // namespace

extern "C" __global__ __vector__ void route_bench(GM_ADDR sym, GM_ADDR local, GM_ADDR bounds, GM_ADDR ops, GM_ADDR rows,
                                                  uint32_t cyclesPerUs)
{
    const uint32_t lane = GetBlockIdx();
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, kScratch);
    auto scratch = reinterpret_cast<__ubuf__ uint8_t*>(buf.Get<uint8_t>().GetPhyAddr());
    auto range = reinterpret_cast<Table>(bounds);
    const uint32_t end = range[lane + 1U];
    const uint64_t start = GetSystemCycle();
    for (uint32_t i = range[lane]; i < end; ++i) {
        Table op = reinterpret_cast<Table>(ops) + uint64_t(i) * kWords;
        if (op[12] == 0U) {
            aclshmemx_udma_qp_quiet(op[10], op[9]);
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
extern "C" int launch_commbench(void* stream, uint8_t* sym, uint8_t* local, uint8_t* bounds, uint8_t* ops,
                                uint8_t* rows, uint32_t cyclesPerUs)
{
    if (!stream || !sym || !local || !bounds || !ops || !rows || !cyclesPerUs) return -1;
    route_bench<<<kLanes, nullptr, stream>>>(sym, local, bounds, ops, rows, cyclesPerUs);
    return 0;
}
#endif
