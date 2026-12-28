// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#include "kernel_operator.h"
#define MEGA_MOE_UDMA_PLAN_HD __host_aicore__
#else
#define MEGA_MOE_UDMA_PLAN_HD
#endif

namespace MegaMoeUdmaPlan {

// Sparse QP mode stored in udmaStages bits [30..31]: 0=dense, 1=on_demand (sparse4).
enum SparseMode : uint32_t {
    kDense = 0U,
    kSparse4 = 1U,  // 4 token QPs / remote peer (1 full 3:1 quartet)
};

constexpr uint32_t kTokenWorkers = 32U;
constexpr uint32_t kSparseLanes = 4U;
constexpr uint32_t kSparseWeightLanes = 8U;
constexpr uint32_t kWeightQuartets = 6U;
constexpr uint32_t kWeightOctets = 3U;  // 3 disjoint 8-QP octets (each = 2 full 3:1 quartets)
constexpr uint32_t kMinWeightQps = kWeightQuartets * 4U;  // 24 QPs (32..55)

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparseWeightLanes(uint32_t lanes)
{
    return lanes == kSparseLanes ? kSparseWeightLanes : 0U;
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparseLanesFromMode(uint32_t mode)
{
    return (mode & 3U) == kSparse4 ? kSparseLanes : 0U;
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparseModeFromLanes(uint32_t lanes)
{
    return lanes == kSparseLanes ? kSparse4 : kDense;
}

MEGA_MOE_UDMA_PLAN_HD constexpr bool SparseActive(uint32_t workers, uint32_t lanes)
{
    return workers == kTokenWorkers && lanes == kSparseLanes;
}

// Every non-self peer has a UDMA quartet, including same-node peers.
MEGA_MOE_UDMA_PLAN_HD constexpr bool UseUdmaForPeer(
    uint32_t rank, uint32_t peer, uint32_t, uint32_t, uint32_t)
{
    return peer != rank;
}

// Symmetric XOR quartet in [0, 7]. For ranksPerNode == 8, every remote node's
// 8 ranks map bijectively onto all 8 quartets for any multiple-of-8 world size.
MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparsePeerQuartet(
    uint32_t rank, uint32_t peer, uint32_t)
{
    const uint32_t d = rank ^ peer;
    return (d ^ (d >> 3U)) & 7U;
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparsePeerWeightQuartet(
    uint32_t rank, uint32_t peer, uint32_t ranksPerNode)
{
    const uint32_t d = rank ^ peer;
    const uint32_t mix = (ranksPerNode == 8U) ? ((d & 7U) ^ (d >> 3U)) : (d ^ (d >> 3U));
    return mix % kWeightQuartets;
}

// Symmetric 8-QP octet in [0, 3): two adjacent 3:1 quartets per remote peer.
MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparsePeerWeightOctet(
    uint32_t rank, uint32_t peer, uint32_t ranksPerNode)
{
    const uint32_t d = rank ^ peer;
    const uint32_t mix = (ranksPerNode == 8U) ? ((d & 7U) ^ (d >> 3U)) : (d ^ (d >> 3U));
    return mix % kWeightOctets;
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint64_t DenseMask(uint32_t qps)
{
    return qps == 0U ? 0ULL : (qps >= 64U ? ~uint64_t{0} : ((uint64_t{1} << qps) - 1ULL));
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint64_t TokenPeerMask(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t ranksPerNode, uint32_t tokenQps, uint32_t lanes)
{
    (void)world;
    if (rank == peer || tokenQps == 0U) return 0ULL;
    if (!SparseActive(tokenQps, lanes)) return DenseMask(tokenQps);
    const uint32_t g = SparsePeerQuartet(rank, peer, ranksPerNode);
    return uint64_t{0xFULL} << (4U * g);
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint64_t WeightPeerMask(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t ranksPerNode,
    uint32_t tokenQps, uint32_t totalQps, uint32_t lanes)
{
    (void)world;
    if (rank == peer || totalQps <= tokenQps) return 0ULL;
    const uint32_t weightQps = totalQps - tokenQps;
    if (!SparseActive(tokenQps, lanes) || weightQps < kMinWeightQps) {
        return DenseMask(totalQps) & ~DenseMask(tokenQps);
    }
    const uint32_t wo = SparsePeerWeightOctet(rank, peer, ranksPerNode);
    const uint32_t base = tokenQps + 8U * wo;
    return uint64_t{0xFFULL} << base;
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint64_t FullPeerMask(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t ranksPerNode,
    uint32_t tokenQps, uint32_t totalQps, uint32_t lanes)
{
    return TokenPeerMask(rank, peer, world, ranksPerNode, tokenQps, lanes) |
           WeightPeerMask(rank, peer, world, ranksPerNode, tokenQps, totalQps, lanes);
}

// Device helper: returns true iff `qp` belongs to `peer`'s sparse token mask,
// and outputs a bijective lane index in [0, 4).
MEGA_MOE_UDMA_PLAN_HD constexpr bool TokenPeerLane(
    uint32_t rank, uint32_t peer, uint32_t qp, uint32_t world, uint32_t ranksPerNode,
    uint32_t workers, uint32_t lanes, uint32_t& lane)
{
    if (!UseUdmaForPeer(rank, peer, world, ranksPerNode, lanes)) return false;
    const uint64_t mask = TokenPeerMask(rank, peer, world, ranksPerNode, workers, lanes);
    if (qp >= workers || ((mask >> qp) & 1ULL) == 0ULL) return false;
    lane = qp & 3U;
    return true;
}

// Device helper: returns true iff weight `qp` (>= tokenQps) belongs to `peer`'s
// sparse replica weight mask, and outputs a bijective lane index in [0, 8).
MEGA_MOE_UDMA_PLAN_HD constexpr bool WeightPeerLane(
    uint32_t rank, uint32_t peer, uint32_t qp, uint32_t world, uint32_t ranksPerNode,
    uint32_t tokenQps, uint32_t totalQps, uint32_t lanes, uint32_t& lane)
{
    if (!UseUdmaForPeer(rank, peer, world, ranksPerNode, lanes)) return false;
    const uint64_t mask = WeightPeerMask(rank, peer, world, ranksPerNode, tokenQps, totalQps, lanes);
    if (qp < tokenQps || qp >= totalQps || ((mask >> qp) & 1ULL) == 0ULL) return false;
    lane = (qp - tokenQps) & 7U;
    return true;
}

MEGA_MOE_UDMA_PLAN_HD constexpr bool WeightQpSelected(
    uint32_t rank, uint32_t peer, uint32_t qp, uint32_t world, uint32_t ranksPerNode,
    uint32_t tokenQps, uint32_t totalQps, uint32_t lanes)
{
    if (lanes == 0U) return true;
    uint32_t lane = 0U;
    return WeightPeerLane(rank, peer, qp, world, ranksPerNode, tokenQps, totalQps, lanes, lane);
}

}  // namespace MegaMoeUdmaPlan

#undef MEGA_MOE_UDMA_PLAN_HD
