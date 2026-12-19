// Copyright (c) 2026, FlexBal contributors

#include "grad_reduce.hpp"

#include <algorithm>
#include <limits>

#include "host_utils.hpp"
#include "kernel_launch.hpp"
#include "shmem.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace deepep::megamoe {
namespace {

void CheckInt32(int64_t value, const char* name)
{
    TORCH_CHECK(
        value >= std::numeric_limits<int32_t>::min() &&
            value <= std::numeric_limits<int32_t>::max(),
        name, " is outside int32 range");
}

}  // namespace

void grad_reduce_targets(
    torch::Tensor target_ptrs,
    uint64_t shmem_base_addr,
    uint64_t reduce_byte_offset,
    torch::Tensor experts_to_copy,
    int64_t epn,
    int64_t hidden,
    int64_t projection,
    int64_t ranks,
    int64_t slots,
    int64_t rank,
    int64_t blocks,
    bool use_udma,
    c10::optional<torch::Tensor> udma_workspace)
{
#ifndef DEEPEP_MEGAMOE_UDMA
    TORCH_CHECK(!use_udma,
                "grad_reduce UDMA kernel support is not enabled in this build; "
                "rebuild with DEEPEP_MEGAMOE_UDMA=ON");
#endif
    CheckNpuContiguous(target_ptrs, "target_ptrs");
    CheckNpuContiguous(experts_to_copy, "experts_to_copy");
    TORCH_CHECK(
        target_ptrs.scalar_type() == torch::kInt64 &&
            target_ptrs.dim() == 1 && target_ptrs.numel() == epn,
        "target_ptrs must be contiguous INT64 [epn]");
    TORCH_CHECK(
        experts_to_copy.scalar_type() == torch::kInt32 &&
            experts_to_copy.dim() == 2 &&
            experts_to_copy.size(0) == ranks &&
            experts_to_copy.size(1) == slots,
        "experts_to_copy must be contiguous INT32 [ranks, slots]");
    TORCH_CHECK(
        target_ptrs.device() == experts_to_copy.device(),
        "target_ptrs and experts_to_copy must be on the same device");
    TORCH_CHECK(
        epn > 0 && hidden > 0 && projection > 0 && ranks > 0 && slots >= 0 &&
            rank >= 0 && rank < ranks && blocks > 0,
        "invalid grad_reduce dimensions, rank or blocks");
    CheckInt32(epn, "epn");
    CheckInt32(hidden, "hidden");
    CheckInt32(projection, "projection");
    CheckInt32(ranks, "ranks");
    CheckInt32(slots, "slots");
    CheckInt32(rank, "rank");
    CheckInt32(blocks, "blocks");

    TORCH_CHECK(shmem_base_addr != 0, "shmem_base_addr must be non-zero");
    TORCH_CHECK(reduce_byte_offset % 32 == 0, "reduce_byte_offset must be 32-byte aligned");
    TORCH_CHECK(
        shmem_base_addr <= std::numeric_limits<uint64_t>::max() - reduce_byte_offset,
        "shmem_base_addr + reduce_byte_offset overflows uint64");
    TORCH_CHECK(
        hidden <= std::numeric_limits<int64_t>::max() / projection,
        "hidden * projection overflows int64");

    const int32_t shmem_ranks = aclshmem_n_pes();
    TORCH_CHECK(shmem_ranks > 0 && ranks == shmem_ranks,
                "grad_reduce_targets requires active SHMEM matching world_size (ranks=",
                ranks, ", aclshmem_n_pes=", shmem_ranks, ")");

    if (use_udma) {
        TORCH_CHECK(udma_workspace.has_value() && udma_workspace->defined(),
                    "UDMA grad_reduce requires udma_workspace");
        CheckNpuContiguous(*udma_workspace, "udma_workspace");
        TORCH_CHECK(
            udma_workspace->scalar_type() == torch::kFloat32 &&
                udma_workspace->device() == target_ptrs.device(),
            "udma_workspace must be FP32 on the same NPU device as target_ptrs");
        TORCH_CHECK(
            ranks <= std::numeric_limits<int64_t>::max() / std::max<int64_t>(slots, 1),
            "ranks * slots overflows int64");
        const int64_t regions = std::max<int64_t>(blocks * 2, ranks * slots);
        constexpr int64_t kUdmaTile = 512 * 1024;
        TORCH_CHECK(
            regions <= std::numeric_limits<int64_t>::max() / (kUdmaTile * static_cast<int64_t>(sizeof(float))),
            "UDMA workspace byte count overflows int64");
        TORCH_CHECK(
            udma_workspace->numel() >= kUdmaTile * regions,
            "udma_workspace must have at least 512*1024*max(blocks*2, ranks*slots) FP32 elements");
    }

    const auto stream = c10_npu::getCurrentNPUStream(target_ptrs.get_device());
    void* reduce_buffers = reinterpret_cast<void*>(shmem_base_addr + reduce_byte_offset);
    int ret = ACL_ERROR_INVALID_PARAM;
    if (use_udma) {
#ifdef DEEPEP_MEGAMOE_UDMA
        ret = moonep_shmem_grad_reduce_targets_udma(
            stream.stream(),
            target_ptrs.data_ptr(),
            reduce_buffers,
            udma_workspace->data_ptr(),
            experts_to_copy.data_ptr<int32_t>(),
            static_cast<int32_t>(epn),
            static_cast<int32_t>(hidden),
            static_cast<int32_t>(projection),
            static_cast<int32_t>(ranks),
            static_cast<int32_t>(slots),
            static_cast<int32_t>(rank),
            static_cast<int32_t>(blocks));
#endif
    } else {
        ret = moonep_shmem_grad_reduce_targets(
            stream.stream(),
            target_ptrs.data_ptr(),
            reduce_buffers,
            experts_to_copy.data_ptr<int32_t>(),
            static_cast<int32_t>(epn),
            static_cast<int32_t>(hidden),
            static_cast<int32_t>(projection),
            static_cast<int32_t>(ranks),
            static_cast<int32_t>(slots),
            static_cast<int32_t>(rank),
            static_cast<int32_t>(blocks));
    }
    TORCH_CHECK(ret == 0, "grad_reduce_targets kernel failed with ACL error: ", ret);

    c10_npu::NPUCachingAllocator::recordStream(target_ptrs.storage().data_ptr(), stream);
    c10_npu::NPUCachingAllocator::recordStream(experts_to_copy.storage().data_ptr(), stream);
    if (use_udma && udma_workspace.has_value() && udma_workspace->defined()) {
        c10_npu::NPUCachingAllocator::recordStream(udma_workspace->storage().data_ptr(), stream);
    }
}

}  // namespace deepep::megamoe
