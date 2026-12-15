// Copyright (c) 2026, FlexBal contributors
#include "kernels/mega_moe/common/mega_moe_transport.hpp"
#define __aicore__
#include "kernels/mega_moe/common/mega_moe_route_experts.hpp"
#undef __aicore__
#include <algorithm>
#include <array>
#include <cassert>
#include <numeric>
#include <random>
#include <vector>

namespace {
using MegaMoeImpl::SplitRouteExperts;
using namespace MegaMoeTransport;
constexpr uint32_t kMode = kFlexRouteSplit | kFlexDirectRows | kFlexProduce | kFlexCombine | 31U;
constexpr uint32_t kWorld = 32U, kAivs = 64U;
constexpr uint32_t kTokens = 4096U, kTopK = 8U;
using Counters = std::array<uint32_t, kAivs>;

void CheckLaunch()
{
    static_assert(UseForwardRouteSplit(kMode, kWorld, kAivs, false));
    static_assert(!UseForwardRouteSplit(kMode, kWorld, kAivs, true));
    for (uint32_t bit = 1; bit; bit <<= 1) {
        bool required = bit & (kMode | kDiagInputs | kDiagActivation | kDiagPublish);
        assert(UseForwardRouteSplit(kMode ^ bit, kWorld, kAivs, false) == !required);
    }
    for (uint32_t n : {1U, 8U, 16U, 32U, 48U, 64U, 96U, 128U}) {
        assert(UseForwardRouteSplit(kMode, n, kAivs, false) == (n == kWorld));
        assert(UseForwardRouteSplit(kMode, kWorld, n, false) == (n == kAivs));
    }
}

// Emulate the direct path's stable compact routes and epoch-tagged counts.
// Random sender order makes omissions or duplicate ownership observable.
// AIV1-only input increments both physical counters. Full-AIV input increments
// each counter once. In both cases the output handshake uses all 64 AIVs.
void Replay(uint32_t slots, const std::vector<int>& ids, uint32_t batch, bool split,
            Counters& counters, std::mt19937& rng)
{
    const uint32_t jobs = split ? kAivs : kWorld;
    const uint32_t experts = kWorld * slots;
    std::vector<uint32_t> counts(experts);
    std::vector<std::vector<uint32_t>> written(experts);
    std::array<uint32_t, kAivs> lanes;
    std::iota(lanes.begin(), lanes.end(), 0U);
    std::shuffle(lanes.begin(), lanes.end(), rng);
    for (auto lane : lanes) {
        if (!split && lane % 2 == 0) continue;
        const auto range = SplitRouteExperts(experts, split ? lane : lane / 2, jobs);
        // Same UB as the paired job, even when the quotient is odd and a
        // range crosses the destination rank boundary.
        assert(range.count <= SplitRouteExperts(experts, lane / 2, kWorld).count);
        assert(range.begin >= 0 && uint32_t(range.begin + range.count) <= experts);
        const uint32_t epoch = ((counters[lane] + 1U) & 127U) | 128U;
        for (int i = 0; i < range.count; ++i) {
            const int expert = range.begin + i;
            assert(!counts[expert]);
            auto& output = written[expert];
            for (uint32_t start = 0; start < ids.size(); start += batch) {
                auto end = std::min<size_t>(start + batch, ids.size());
                for (uint32_t pos = start; pos < end; ++pos)
                    if (ids[pos] == expert) output.push_back(pos);
            }
            assert(output.size() <= kTokens);
            counts[expert] = (epoch << 24U) | uint32_t(output.size());
        }
    }
    // Every expert has exactly one publisher (also zero-count experts)
    // before any rank handshake. Even lanes with no work join both barriers.
    for (auto c : counts) assert(c >> 24U);
    std::shuffle(lanes.begin(), lanes.end(), rng);
    for (auto lane : lanes) {
        if (split) ++counters[lane];
        else if (lane % 2) counters[lane] = ++counters[lane - 1];
    }
    const uint32_t expected = (counters[0] & 127U) | 128U;
    for (auto c : counters) assert(c == counters[0]);
    std::vector<uint32_t> consumed(experts);
    for (uint32_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0) continue;
        auto e = ids[i];
        assert(consumed[e] < written[e].size() && written[e][consumed[e]] == i);
        ++consumed[e];
    }
    for (uint32_t e = 0; e < experts; ++e)
        assert(counts[e] == ((expected << 24U) | consumed[e]));
    for (auto& c : counters) ++c;
}

void CheckRoutes(uint32_t slots)
{
    std::mt19937 rng(slots);
    Counters counters;
    counters.fill(126);
    std::vector<int> ids(kTokens * kTopK, -1);
    Replay(slots, ids, 256U, false, counters, rng);
    for (uint32_t token = 0; token < kTokens; ++token) {
        // One full-capacity expert, partial groups, guest slots, masked IDs.
        ids[token * kTopK] = 0;
        uint32_t first = rng() % (slots * kWorld - 1);
        for (uint32_t i = 1; i < kTopK; ++i)
            if (rng() % 7) ids[token * kTopK + i] = 1 + (first + i) % (slots * kWorld - 1);
    }
    Replay(slots, ids, 3328U, true, counters, rng);
    Replay(slots, ids, 6144U, false, counters, rng);
    Replay(slots, ids, 1024U, true, counters, rng);
    for (auto c : counters) assert(c == 134U);
}
}  // namespace

int main()
{
    CheckLaunch();
    for (uint32_t slots : {1U, 3U, 8U, 15U, 16U, 17U}) CheckRoutes(slots);
}
