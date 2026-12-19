// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <cstdint>

#include <torch/extension.h>

namespace deepep::megamoe {

/**
 * Reduce replica weight gradients from a SHMEM reduce bank into local FP32
 * main_grad expert slices via MoonEP's pure-AIV MTE or UDMA kernel.
 */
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
    bool use_udma = false,
    c10::optional<torch::Tensor> udma_workspace = c10::nullopt);

}  // namespace deepep::megamoe
