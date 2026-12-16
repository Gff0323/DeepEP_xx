// SPDX-License-Identifier: Apache-2.0
// Adapted from MoonEP npu_patch/native/kernels/moonep_grad_reduce_udma.cpp.

#include <cstdint>

#include "acl/acl.h"
#include "kernel_operator.h"
#include "shmem.h"

#include "kernel_launch.hpp"

using namespace AscendC;

namespace moonEP {
namespace gradReduceUdma {

constexpr int32_t kUbTotalBytes = 188 * 1024;
constexpr uint64_t kUbScratchOffset = 64;

constexpr int32_t kTileElements = 12 * 1024;
constexpr int32_t kTileBytes = kTileElements * static_cast<int32_t>(sizeof(float));
constexpr int32_t kUdmaWqeBytes = 8 * 1024;

constexpr int64_t kWorkspaceRegionElements = 512 * 1024;
constexpr int64_t kDedicatedChunkElements = 256 * 1024;
constexpr int64_t kWaveChunkElements = 256 * 1024;
constexpr int32_t kMaxBatchContribs = 32;

constexpr int64_t kFp32PerCacheline = 32 / sizeof(float);
constexpr int64_t kClearTileCachelines = kTileElements / kFp32PerCacheline;

static_assert(
    kUbScratchOffset + 3 * kTileBytes + kUdmaWqeBytes <= kUbTotalBytes,
    "UB tiles and UDMA WQE staging overlap cann-shmem reserved region");

__aicore__ inline int32_t GetWorkerIndex()
{
    const int32_t sub_blocks = static_cast<int32_t>(GetSubBlockNum());
    return sub_blocks > 0 ?
        static_cast<int32_t>(GetBlockIdx()) / sub_blocks : 0;
}

__aicore__ inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

__aicore__ inline int64_t AlignUp8(int64_t value)
{
    return ((value + kFp32PerCacheline - 1) / kFp32PerCacheline) * kFp32PerCacheline;
}

__aicore__ inline LocalTensor<float> MakeFp32Local(
    __ubuf__ float* address,
    int32_t elements,
    TPosition position)
{
    LocalTensor<float> tensor;
    tensor.address_.logicPos = static_cast<uint8_t>(position);
    tensor.address_.bufferAddr = reinterpret_cast<uint64_t>(address);
    tensor.address_.dataLen =
        static_cast<uint32_t>((static_cast<int64_t>(elements) * sizeof(float) + 31) & ~31);
    return tensor;
}

__aicore__ inline void LoadFp32(
    LocalTensor<float> dst,
    __gm__ float* src,
    int32_t elements)
{
    GlobalTensor<float> src_tensor;
    src_tensor.SetGlobalBuffer(src);
    DataCopyExtParams params(
        1, static_cast<uint32_t>(elements * sizeof(float)), 0, 0, 0);
    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    DataCopyPad(dst, src_tensor, params, pad);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void StoreFp32(
    __gm__ float* dst,
    LocalTensor<float> src,
    int32_t elements)
{
    GlobalTensor<float> dst_tensor;
    dst_tensor.SetGlobalBuffer(dst);
    DataCopyExtParams params(
        1, static_cast<uint32_t>(elements * sizeof(float)), 0, 0, 0);
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(dst_tensor, src, params);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void StartLocalTileLoad(
    __ubuf__ float* dst,
    __gm__ float* src,
    int32_t elements,
    uint32_t event_id)
{
    auto dst_local = MakeFp32Local(dst, elements, TPosition::VECIN);
    GlobalTensor<float> src_tensor;
    src_tensor.SetGlobalBuffer(src);
    DataCopyExtParams params(
        1, static_cast<uint32_t>(elements * sizeof(float)), 0, 0, 0);
    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    DataCopyPad(dst_local, src_tensor, params, pad);
    SetFlag<HardEvent::MTE2_V>(event_id);
}

__aicore__ inline void AccumulateSingleSourceChunk(
    __gm__ float* dst,
    __gm__ float* src,
    __ubuf__ float* accum_ub,
    __ubuf__ float* src_ub,
    int64_t chunk_elems)
{
    for (int64_t offset = 0; offset < chunk_elems; offset += kTileElements) {
        const int32_t elements = static_cast<int32_t>(
            chunk_elems - offset < kTileElements ?
                chunk_elems - offset : kTileElements);
        auto accum_in = MakeFp32Local(accum_ub, elements, TPosition::VECIN);
        auto accum_out = MakeFp32Local(accum_ub, elements, TPosition::VECOUT);
        auto src_in = MakeFp32Local(src_ub, elements, TPosition::VECIN);

        GlobalTensor<float> dst_gm, src_gm;
        dst_gm.SetGlobalBuffer(dst + offset);
        src_gm.SetGlobalBuffer(src + offset);
        DataCopyExtParams params(
            1, static_cast<uint32_t>(elements * sizeof(float)), 0, 0, 0);
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};

        DataCopyPad(accum_in, dst_gm, params, pad);
        DataCopyPad(src_in, src_gm, params, pad);
        PipeBarrier<PIPE_ALL>();

        Add(accum_out, accum_in, src_in, elements);
        PipeBarrier<PIPE_ALL>();

        DataCopyPad(dst_gm, accum_out, params);
        PipeBarrier<PIPE_ALL>();
    }
}

struct WaveDesc {
    int32_t local_expert;
    int64_t chunk_begin;
    int64_t chunk_elems;
    int64_t slot_stride;
    int32_t count;
    int32_t pe[kMaxBatchContribs];
    int32_t slot[kMaxBatchContribs];
    int32_t ws_idx[kMaxBatchContribs];
};

struct WaveCursor {
    int32_t epn;
    int32_t rank;
    int32_t slots;
    int64_t matrix;
    int64_t reduce_entries;
    int64_t wave_chunk_elems;
    int32_t max_remote_per_bank;

    int32_t cur_local_expert;
    int64_t batch_rb_next;
    int64_t cur_chunk_begin;
    bool has_batch;

    int32_t batch_count;
    int32_t batch_pe[kMaxBatchContribs];
    int32_t batch_slot[kMaxBatchContribs];
    int32_t batch_ws_idx[kMaxBatchContribs];

    __aicore__ inline void Init(
        int32_t epn_in,
        int32_t rank_in,
        int32_t slots_in,
        int64_t matrix_in,
        int64_t reduce_entries_in,
        int64_t wave_chunk_in,
        int32_t max_remote_in)
    {
        epn = epn_in;
        rank = rank_in;
        slots = slots_in;
        matrix = matrix_in;
        reduce_entries = reduce_entries_in;
        wave_chunk_elems = wave_chunk_in;
        max_remote_per_bank = max_remote_in;
        cur_local_expert = 0;
        batch_rb_next = 0;
        cur_chunk_begin = 0;
        has_batch = false;
        batch_count = 0;
    }

    __aicore__ inline bool LoadNextBatch(const __gm__ int32_t* plan)
    {
        while (cur_local_expert < epn) {
            const int32_t global_expert = rank * epn + cur_local_expert;
            int32_t cnt = 0;
            int32_t remote_cnt = 0;
            int64_t rb = batch_rb_next;
            while (rb < reduce_entries) {
                if (plan[rb] == global_expert) {
                    const int32_t pe = static_cast<int32_t>(rb / slots);
                    const int32_t slot = static_cast<int32_t>(rb % slots);
                    const bool is_remote = (pe != rank);
                    if (cnt >= kMaxBatchContribs ||
                        (is_remote && remote_cnt >= max_remote_per_bank)) {
                        break;
                    }
                    batch_pe[cnt] = pe;
                    batch_slot[cnt] = slot;
                    batch_ws_idx[cnt] = is_remote ? remote_cnt++ : -1;
                    ++cnt;
                }
                ++rb;
            }
            if (cnt > 0) {
                batch_count = cnt;
                batch_rb_next = rb;
                cur_chunk_begin = 0;
                has_batch = true;
                return true;
            }
            ++cur_local_expert;
            batch_rb_next = 0;
        }
        has_batch = false;
        return false;
    }

    __aicore__ inline bool Advance(const __gm__ int32_t* plan, WaveDesc& out)
    {
        if (!has_batch || cur_chunk_begin >= matrix) {
            if (has_batch && batch_rb_next >= reduce_entries) {
                ++cur_local_expert;
                batch_rb_next = 0;
            }
            if (!LoadNextBatch(plan)) {
                return false;
            }
        }
        const int64_t remain = matrix - cur_chunk_begin;
        const int64_t chunk_elems =
            remain < wave_chunk_elems ? remain : wave_chunk_elems;
        out.local_expert = cur_local_expert;
        out.chunk_begin = cur_chunk_begin;
        out.chunk_elems = chunk_elems;
        out.slot_stride = AlignUp8(chunk_elems);
        out.count = batch_count;
        for (int32_t i = 0; i < batch_count; ++i) {
            out.pe[i] = batch_pe[i];
            out.slot[i] = batch_slot[i];
            out.ws_idx[i] = batch_ws_idx[i];
        }
        cur_chunk_begin += chunk_elems;
        return true;
    }
};

__aicore__ inline void ComputeQpSubRange(
    int64_t chunk_elems,
    uint32_t qp_num,
    uint32_t q,
    int64_t& sub_begin,
    int64_t& sub_elems)
{
    const int64_t total_lines = CeilDiv(chunk_elems, kFp32PerCacheline);
    const int64_t line_begin =
        (static_cast<int64_t>(q) * total_lines) / static_cast<int64_t>(qp_num);
    const int64_t line_end =
        (static_cast<int64_t>(q + 1U) * total_lines) / static_cast<int64_t>(qp_num);
    sub_begin = line_begin * kFp32PerCacheline;
    int64_t sub_end = line_end * kFp32PerCacheline;
    if (sub_begin > chunk_elems) {
        sub_begin = chunk_elems;
    }
    if (sub_end > chunk_elems) {
        sub_end = chunk_elems;
    }
    sub_elems = sub_end - sub_begin;
}

__aicore__ inline void IssueWaveUdmaGet(
    const WaveDesc& w,
    __gm__ float* bank,
    __gm__ float* reduce,
    __ubuf__ float* wqe_ub,
    int64_t matrix,
    uint32_t qp_num,
    int32_t coreIdx,
    int32_t coreNum)
{
    for (int32_t k = 0; k < w.count; ++k) {
        if (w.ws_idx[k] < 0) {
            continue;
        }
        const int32_t src_pe = w.pe[k];
        const int32_t src_slot = w.slot[k];
        __gm__ float* dst_base =
            bank + static_cast<int64_t>(w.ws_idx[k]) * w.slot_stride;
        __gm__ float* src_base =
            reduce + static_cast<int64_t>(src_slot) * matrix + w.chunk_begin;
        for (uint32_t q = 0; q < qp_num; ++q) {
            int64_t sub_begin = 0;
            int64_t sub_elems = 0;
            ComputeQpSubRange(w.chunk_elems, qp_num, q, sub_begin, sub_elems);
            if (sub_elems <= 0) {
                continue;
            }
            const int32_t owner = static_cast<int32_t>(
                (static_cast<uint32_t>(src_pe) * qp_num + q) %
                static_cast<uint32_t>(coreNum));
            if (coreIdx == owner) {
                aclshmemx_udma_qp_get_nbi<float, PIPE_MTE3>(
                    dst_base + sub_begin,
                    src_base + sub_begin,
                    wqe_ub,
                    static_cast<uint32_t>(sub_elems),
                    src_pe,
                    q,
                    EVENT_ID0);
            }
        }
    }
}

__aicore__ inline void QuietWaveUdmaGet(
    const WaveDesc& w,
    uint32_t qp_num,
    int32_t coreIdx,
    int32_t coreNum)
{
    for (int32_t k = 0; k < w.count; ++k) {
        if (w.ws_idx[k] < 0) {
            continue;
        }
        const int32_t src_pe = w.pe[k];
        bool seen = false;
        for (int32_t j = 0; j < k; ++j) {
            if (w.ws_idx[j] >= 0 && w.pe[j] == src_pe) {
                seen = true;
                break;
            }
        }
        if (seen) {
            continue;
        }
        for (uint32_t q = 0; q < qp_num; ++q) {
            int64_t sub_begin = 0;
            int64_t sub_elems = 0;
            ComputeQpSubRange(w.chunk_elems, qp_num, q, sub_begin, sub_elems);
            if (sub_elems <= 0) {
                continue;
            }
            const int32_t owner = static_cast<int32_t>(
                (static_cast<uint32_t>(src_pe) * qp_num + q) %
                static_cast<uint32_t>(coreNum));
            if (coreIdx == owner) {
                aclshmemx_udma_qp_quiet(src_pe, q);
            }
        }
    }
}

__aicore__ inline void AccumulateWave(
    const WaveDesc& w,
    __gm__ float* grads,
    const __gm__ uint64_t* target_ptrs,
    __gm__ float* bank,
    __gm__ float* reduce,
    __ubuf__ float* accum_ub,
    __ubuf__ float* reduce_ping_ub,
    __ubuf__ float* reduce_pong_ub,
    int64_t matrix,
    bool pointer_targets,
    int32_t coreIdx,
    int32_t coreNum)
{
    if (w.count <= 0) {
        return;
    }
    __gm__ float* accum_grads = pointer_targets ?
        reinterpret_cast<__gm__ float*>(target_ptrs[w.local_expert]) :
        grads;
    const int32_t accum_local_expert = pointer_targets ? 0 : w.local_expert;
    __gm__ float* dst_chunk_base =
        accum_grads + static_cast<int64_t>(accum_local_expert) * matrix + w.chunk_begin;

    const int64_t num_tiles = CeilDiv(w.chunk_elems, kTileElements);
    for (int64_t tile = coreIdx; tile < num_tiles; tile += coreNum) {
        const int64_t tile_off = tile * kTileElements;
        const int32_t elements = static_cast<int32_t>(
            w.chunk_elems - tile_off < kTileElements ?
                w.chunk_elems - tile_off : kTileElements);
        __gm__ float* dst_tile = dst_chunk_base + tile_off;

        auto accum_in = MakeFp32Local(accum_ub, elements, TPosition::VECIN);
        auto accum_out = MakeFp32Local(accum_ub, elements, TPosition::VECOUT);
        LoadFp32(accum_in, dst_tile, elements);

        __gm__ float* src0 = (w.ws_idx[0] >= 0) ?
            (bank + static_cast<int64_t>(w.ws_idx[0]) * w.slot_stride + tile_off) :
            (reduce + static_cast<int64_t>(w.slot[0]) * matrix + w.chunk_begin + tile_off);
        StartLocalTileLoad(reduce_ping_ub, src0, elements, EVENT_ID2);

        bool ping_pending = false;
        bool pong_pending = false;
        int32_t cur_buf = 0;

        for (int32_t k = 0; k < w.count; ++k) {
            const uint32_t cur_event = (cur_buf == 0) ? EVENT_ID2 : EVENT_ID3;
            __ubuf__ float* cur_ub = (cur_buf == 0) ? reduce_ping_ub : reduce_pong_ub;

            WaitFlag<HardEvent::MTE2_V>(cur_event);

            if (k + 1 < w.count) {
                const int32_t next_buf = 1 - cur_buf;
                const uint32_t next_event = (next_buf == 0) ? EVENT_ID2 : EVENT_ID3;
                __ubuf__ float* next_ub = (next_buf == 0) ? reduce_ping_ub : reduce_pong_ub;

                if (next_buf == 0 && ping_pending) {
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    ping_pending = false;
                } else if (next_buf == 1 && pong_pending) {
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    pong_pending = false;
                }

                __gm__ float* src_next = (w.ws_idx[k + 1] >= 0) ?
                    (bank + static_cast<int64_t>(w.ws_idx[k + 1]) * w.slot_stride + tile_off) :
                    (reduce + static_cast<int64_t>(w.slot[k + 1]) * matrix + w.chunk_begin + tile_off);
                StartLocalTileLoad(next_ub, src_next, elements, next_event);
            }

            auto reduce_local = MakeFp32Local(cur_ub, elements, TPosition::VECIN);
            Add(accum_out, accum_in, reduce_local, elements);

            SetFlag<HardEvent::V_MTE2>(cur_event);
            if (cur_buf == 0) {
                ping_pending = true;
            } else {
                pong_pending = true;
            }
            cur_buf = 1 - cur_buf;
        }

        if (ping_pending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        }
        if (pong_pending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        }

        StoreFp32(dst_tile, accum_out, elements);
    }
}

__aicore__ inline void InitZeroTile(__ubuf__ float* zero_ub)
{
    auto zero_local = MakeFp32Local(
        zero_ub, kTileElements, TPosition::VECOUT);
    Duplicate(zero_local, 0.0F, kTileElements);
    PipeBarrier<PIPE_ALL>();
}

// Partition local storage by cacheline so adjacent slots are never written
// to the same cacheline by different AIV workers.
__aicore__ inline void ClearLocalSlots(
    __gm__ float* reduce,
    const __gm__ int32_t* plan,
    __ubuf__ float* zero_ub,
    int64_t matrix,
    int32_t slots,
    int32_t rank,
    int32_t block,
    int32_t block_count)
{
    if (slots <= 0) {
        return;
    }
    constexpr int64_t local_begin = 0;
    const int64_t local_end = static_cast<int64_t>(slots) * matrix;
    const int64_t first_line = local_begin / kFp32PerCacheline;
    const int64_t line_end = CeilDiv(local_end, kFp32PerCacheline);
    const int64_t total_chunks =
        CeilDiv(line_end - first_line, kClearTileCachelines);
    if (block >= total_chunks) {
        return;
    }
    InitZeroTile(zero_ub);
    auto zero_local = MakeFp32Local(
        zero_ub, kTileElements, TPosition::VECOUT);
    for (int64_t chunk = block; chunk < total_chunks; chunk += block_count) {
        const int64_t chunk_first_line =
            first_line + chunk * kClearTileCachelines;
        const int64_t chunk_line_end =
            chunk_first_line + kClearTileCachelines < line_end ?
                chunk_first_line + kClearTileCachelines : line_end;
        const int64_t chunk_begin =
            chunk_first_line * kFp32PerCacheline > local_begin ?
                chunk_first_line * kFp32PerCacheline : local_begin;
        const int64_t chunk_end =
            chunk_line_end * kFp32PerCacheline < local_end ?
                chunk_line_end * kFp32PerCacheline : local_end;
        const int32_t first_slot = static_cast<int32_t>(
            (chunk_begin - local_begin) / matrix);
        const int32_t last_slot = static_cast<int32_t>(
            (chunk_end - 1 - local_begin) / matrix);
        for (int32_t slot = first_slot; slot <= last_slot; ++slot) {
            if (plan[static_cast<int64_t>(rank) * slots + slot] < 0) {
                continue;
            }
            const int64_t slot_begin = static_cast<int64_t>(slot) * matrix;
            const int64_t slot_end = slot_begin + matrix;
            const int64_t begin =
                chunk_begin > slot_begin ? chunk_begin : slot_begin;
            const int64_t end =
                chunk_end < slot_end ? chunk_end : slot_end;
            StoreFp32(
                reduce + begin,
                zero_local,
                static_cast<int32_t>(end - begin));
        }
    }
}

__aicore__ inline void RunDedicatedQpPath(
    __gm__ float* grads,
    const __gm__ uint64_t* target_ptrs,
    __gm__ float* reduce,
    __gm__ float* workspace,
    const __gm__ int32_t* plan,
    __ubuf__ float* accum_ub,
    __ubuf__ float* src_ub,
    __ubuf__ float* wqe_ub,
    int32_t epn,
    int64_t matrix,
    int32_t ranks,
    int32_t slots,
    int32_t rank,
    int32_t coreIdx,
    int32_t coreNum,
    uint32_t qp_num,
    bool pointer_targets)
{
    const int64_t reduce_entries = static_cast<int64_t>(ranks) * slots;
    // Allocate dedicated QPs top-down from qp_num - 1 so async reduce_stream
    // avoids lower QP indices owned by MegaMoE's main-stream transport.
    const uint32_t qp_idx = qp_num - 1U - static_cast<uint32_t>(coreIdx);
    __gm__ float* ws[2] = {
        workspace + static_cast<int64_t>(2 * coreIdx) * kWorkspaceRegionElements,
        workspace + static_cast<int64_t>(2 * coreIdx + 1) * kWorkspaceRegionElements,
    };

    int64_t chunk_size = kDedicatedChunkElements;
    if (static_cast<int64_t>(epn) * CeilDiv(matrix, chunk_size) < coreNum) {
        chunk_size = AlignUp8(CeilDiv(static_cast<int64_t>(epn) * matrix, coreNum));
        if (chunk_size < kTileElements) {
            chunk_size = kTileElements;
        }
        if (chunk_size > kDedicatedChunkElements) {
            chunk_size = kDedicatedChunkElements;
        }
    }

    const int64_t chunks_per_expert = CeilDiv(matrix, chunk_size);
    const int64_t total_tasks = static_cast<int64_t>(epn) * chunks_per_expert;

    for (int64_t task = coreIdx; task < total_tasks; task += coreNum) {
        const int32_t local_expert = static_cast<int32_t>(task / chunks_per_expert);
        const int64_t chunk_idx = task % chunks_per_expert;
        const int64_t chunk_begin = chunk_idx * chunk_size;
        const int64_t chunk_elems =
            matrix - chunk_begin < chunk_size ? matrix - chunk_begin : chunk_size;
        const int32_t global_expert = rank * epn + local_expert;

        int64_t cur_rb = 0;
        while (cur_rb < reduce_entries && plan[cur_rb] != global_expert) {
            ++cur_rb;
        }
        if (cur_rb >= reduce_entries) {
            continue;
        }

        __gm__ float* accum_grads = pointer_targets ?
            reinterpret_cast<__gm__ float*>(target_ptrs[local_expert]) :
            grads;
        const int32_t accum_local_expert = pointer_targets ? 0 : local_expert;
        __gm__ float* dst_chunk =
            accum_grads + static_cast<int64_t>(accum_local_expert) * matrix + chunk_begin;

        int32_t cur_buf = 0;
        const int32_t first_pe = static_cast<int32_t>(cur_rb / slots);
        const int32_t first_slot = static_cast<int32_t>(cur_rb % slots);
        if (first_pe != rank) {
            aclshmemx_udma_qp_get_nbi<float, PIPE_MTE3>(
                ws[0],
                reduce + static_cast<int64_t>(first_slot) * matrix + chunk_begin,
                wqe_ub,
                static_cast<uint32_t>(chunk_elems),
                first_pe,
                qp_idx,
                EVENT_ID0);
        }

        while (cur_rb < reduce_entries) {
            const int32_t cur_pe = static_cast<int32_t>(cur_rb / slots);
            const int32_t cur_slot = static_cast<int32_t>(cur_rb % slots);
            __gm__ float* src_gm = nullptr;
            if (cur_pe != rank) {
                aclshmemx_udma_qp_quiet(cur_pe, qp_idx);
                src_gm = ws[cur_buf];
            } else {
                src_gm = reduce + static_cast<int64_t>(cur_slot) * matrix + chunk_begin;
            }

            int64_t next_rb = cur_rb + 1;
            while (next_rb < reduce_entries && plan[next_rb] != global_expert) {
                ++next_rb;
            }
            if (next_rb < reduce_entries) {
                const int32_t next_pe = static_cast<int32_t>(next_rb / slots);
                const int32_t next_slot = static_cast<int32_t>(next_rb % slots);
                if (next_pe != rank) {
                    aclshmemx_udma_qp_get_nbi<float, PIPE_MTE3>(
                        ws[1 - cur_buf],
                        reduce + static_cast<int64_t>(next_slot) * matrix + chunk_begin,
                        wqe_ub,
                        static_cast<uint32_t>(chunk_elems),
                        next_pe,
                        qp_idx,
                        EVENT_ID0);
                }
            }

            AccumulateSingleSourceChunk(
                dst_chunk, src_gm, accum_ub, src_ub, chunk_elems);

            cur_rb = next_rb;
            cur_buf = 1 - cur_buf;
        }
    }
}

__aicore__ inline void RunWavePingPongPath(
    __gm__ float* grads,
    const __gm__ uint64_t* target_ptrs,
    __gm__ float* reduce,
    __gm__ float* workspace,
    const __gm__ int32_t* plan,
    __ubuf__ float* accum_ub,
    __ubuf__ float* reduce_ping_ub,
    __ubuf__ float* reduce_pong_ub,
    __ubuf__ float* wqe_ub,
    int32_t epn,
    int64_t matrix,
    int32_t ranks,
    int32_t slots,
    int32_t rank,
    int32_t coreIdx,
    int32_t coreNum,
    uint32_t qp_num,
    bool pointer_targets)
{
    const int64_t reduce_entries = static_cast<int64_t>(ranks) * slots;
    const int64_t bank_elems = static_cast<int64_t>(coreNum) * kWorkspaceRegionElements;
    __gm__ float* bank_ptr[2] = {
        workspace,
        workspace + bank_elems,
    };

    const int64_t wave_chunk_elems =
        matrix < kWaveChunkElements ? matrix : kWaveChunkElements;
    const int64_t max_slot_stride = AlignUp8(wave_chunk_elems);
    int64_t max_remote_i64 = bank_elems / max_slot_stride;
    if (max_remote_i64 > kMaxBatchContribs) {
        max_remote_i64 = kMaxBatchContribs;
    }
    const int32_t max_remote_per_bank = static_cast<int32_t>(max_remote_i64);

    WaveCursor cursor{};
    cursor.Init(
        epn,
        rank,
        slots,
        matrix,
        reduce_entries,
        wave_chunk_elems,
        max_remote_per_bank);

    WaveDesc cur_wave{};
    WaveDesc next_wave{};
    if (!cursor.Advance(plan, cur_wave)) {
        return;
    }

    int32_t cur_bank = 0;
    IssueWaveUdmaGet(
        cur_wave,
        bank_ptr[cur_bank],
        reduce,
        wqe_ub,
        matrix,
        qp_num,
        coreIdx,
        coreNum);

    while (true) {
        QuietWaveUdmaGet(cur_wave, qp_num, coreIdx, coreNum);
        PipeBarrier<PIPE_ALL>();
        aclshmemi_sync_core<true>();

        const bool has_next = cursor.Advance(plan, next_wave);
        if (has_next) {
            IssueWaveUdmaGet(
                next_wave,
                bank_ptr[1 - cur_bank],
                reduce,
                wqe_ub,
                matrix,
                qp_num,
                coreIdx,
                coreNum);
        }

        AccumulateWave(
            cur_wave,
            grads,
            target_ptrs,
            bank_ptr[cur_bank],
            reduce,
            accum_ub,
            reduce_ping_ub,
            reduce_pong_ub,
            matrix,
            pointer_targets,
            coreIdx,
            coreNum);

        if (!has_next) {
            break;
        }
        cur_wave = next_wave;
        cur_bank = 1 - cur_bank;
    }
}

}  // namespace gradReduceUdma
}  // namespace moonEP

using namespace moonEP::gradReduceUdma;

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void MoonEPShmemGradReduceUdmaFused(
    uint64_t ffts_addr,
    GM_ADDR expert_grads_addr,
    GM_ADDR reduce_buffers_addr,
    GM_ADDR workspace_addr,
    GM_ADDR experts_to_copy_addr,
    int32_t epn,
    int32_t hidden,
    int32_t projection,
    int32_t ranks,
    int32_t slots,
    int32_t rank,
    bool pointer_targets)
{
    util_set_ffts_config(ffts_addr);
    if ASCEND_IS_AIC {
        return;
    }

    const int32_t coreIdx = GetWorkerIndex();
    const int32_t coreNum = static_cast<int32_t>(GetBlockNum());
    const int64_t matrix = static_cast<int64_t>(hidden) * projection;

    auto* grads = reinterpret_cast<__gm__ float*>(expert_grads_addr);
    auto* target_ptrs = reinterpret_cast<__gm__ uint64_t*>(expert_grads_addr);
    auto* reduce = reinterpret_cast<__gm__ float*>(reduce_buffers_addr);
    auto* workspace = reinterpret_cast<__gm__ float*>(workspace_addr);
    auto* plan = reinterpret_cast<__gm__ int32_t*>(experts_to_copy_addr);

    auto* accum_ub = reinterpret_cast<__ubuf__ float*>(kUbScratchOffset);
    auto* reduce_ping_ub = reinterpret_cast<__ubuf__ float*>(
        kUbScratchOffset + kTileBytes);
    auto* reduce_pong_ub = reinterpret_cast<__ubuf__ float*>(
        kUbScratchOffset + 2 * kTileBytes);
    auto* wqe_ub = reinterpret_cast<__ubuf__ float*>(
        kUbScratchOffset + 3 * kTileBytes);

    Duplicate(
        MakeFp32Local(
            wqe_ub,
            static_cast<int32_t>(kUdmaWqeBytes / sizeof(float)),
            TPosition::VECOUT),
        0.0F,
        static_cast<int32_t>(kUdmaWqeBytes / sizeof(float)));
    SetFlag<HardEvent::V_S>(EVENT_ID4);
    WaitFlag<HardEvent::V_S>(EVENT_ID4);

    if (slots > 0 && static_cast<int64_t>(ranks) * slots > 0) {
        __gm__ aclshmemi_aiv_udma_info_t* udma_info = aclshmemi_udma_qp_info_fetch();
        const uint32_t raw_qp_num = (udma_info != nullptr) ? udma_info->qp_num : 1U;
        const uint32_t qp_num = (raw_qp_num > 0U) ? raw_qp_num : 1U;

        if (qp_num >= static_cast<uint32_t>(coreNum)) {
            RunDedicatedQpPath(
                grads,
                target_ptrs,
                reduce,
                workspace,
                plan,
                accum_ub,
                reduce_ping_ub,
                wqe_ub,
                epn,
                matrix,
                ranks,
                slots,
                rank,
                coreIdx,
                coreNum,
                qp_num,
                pointer_targets);
        } else {
            RunWavePingPongPath(
                grads,
                target_ptrs,
                reduce,
                workspace,
                plan,
                accum_ub,
                reduce_ping_ub,
                reduce_pong_ub,
                wqe_ub,
                epn,
                matrix,
                ranks,
                slots,
                rank,
                coreIdx,
                coreNum,
                qp_num,
                pointer_targets);
        }
    }

    PipeBarrier<PIPE_ALL>();
    // Preserve dense/target completion for both address contracts. Idle AIVs join too.
    aclshmemx_barrier_all_vec();
    ClearLocalSlots(
        reduce,
        plan,
        accum_ub,
        matrix,
        slots,
        rank,
        coreIdx,
        coreNum);
    PipeBarrier<PIPE_ALL>();
}

static int LaunchGradReduceUdma(
    void* stream,
    void* expert_grads,
    void* reduce_buffers,
    void* workspace,
    const int32_t* experts_to_copy,
    int32_t epn,
    int32_t hidden,
    int32_t projection,
    int32_t ranks,
    int32_t slots,
    int32_t rank,
    int32_t blocks,
    bool pointer_targets)
{
    if (stream == nullptr || expert_grads == nullptr ||
        reduce_buffers == nullptr || experts_to_copy == nullptr ||
        workspace == nullptr || epn <= 0 || hidden <= 0 ||
        projection <= 0 || ranks <= 0 || slots < 0 || rank < 0 ||
        rank >= ranks || blocks <= 0) {
        return ACL_ERROR_INVALID_PARAM;
    }

    if (pointer_targets) {
        // Preserve an existing error instead of erasing the first failure.
        const auto status = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
        if (status != ACL_SUCCESS) {
            return status;
        }
    } else {
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    }
    const int32_t shmem_ranks = aclshmem_n_pes();
    if (shmem_ranks <= 0 || ranks != shmem_ranks) {
        return ACL_ERROR_INVALID_PARAM;
    }

    MoonEPShmemGradReduceUdmaFused<<<blocks, nullptr, stream>>>(
        shmemx_get_ffts_config(),
        reinterpret_cast<uint8_t*>(expert_grads),
        reinterpret_cast<uint8_t*>(reduce_buffers),
        reinterpret_cast<uint8_t*>(workspace),
        reinterpret_cast<uint8_t*>(const_cast<int32_t*>(experts_to_copy)),
        epn, hidden, projection, ranks, slots, rank, pointer_targets);

    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" __attribute__((visibility("default"))) int moonep_shmem_grad_reduce_udma(
    void* stream, void* expert_grads, void* reduce_buffers, void* workspace,
    const int32_t* experts_to_copy, int32_t epn, int32_t hidden,
    int32_t projection, int32_t ranks, int32_t slots, int32_t rank,
    int32_t blocks)
{
    return LaunchGradReduceUdma(stream, expert_grads, reduce_buffers, workspace,
        experts_to_copy, epn, hidden, projection, ranks, slots, rank, blocks, false);
}

extern "C" __attribute__((visibility("default"))) int moonep_shmem_grad_reduce_targets_udma(
    void* stream, void* target_ptrs, void* reduce_buffers, void* workspace,
    const int32_t* experts_to_copy, int32_t epn, int32_t hidden,
    int32_t projection, int32_t ranks, int32_t slots, int32_t rank,
    int32_t blocks)
{
    return LaunchGradReduceUdma(stream, target_ptrs, reduce_buffers, workspace,
        experts_to_copy, epn, hidden, projection, ranks, slots, rank, blocks, true);
}
