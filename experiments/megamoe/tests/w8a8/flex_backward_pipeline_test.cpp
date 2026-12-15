// Copyright (c) 2026, FlexBal contributors
// Host-only. Build with a C++17 compiler and -I experiments/megamoe/csrc.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "kernels/mega_moe/common/mega_moe_gradient_tiles.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_early_dx.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_vector_pipeline.hpp"

namespace {
using namespace MegaMoeTrainW8A8;

// The shifted dY payload of a hot home includes both MX data and scales.
// A complete row of dX may be written early only outside both intervals.
void CheckDxAliasing()
{
    constexpr uint64_t h = 3584;
    for (uint32_t m = 1; m <= 78080; m += 13) {
        const auto groups = (m + 255U) / 256U;
        for (uint32_t packed : {0U, 3712U}) {
            const uint64_t pitch = packed ? packed : h + h / 32U;
            const uint32_t prefix = uint32_t(m * (2U * h - pitch) / (256U * 2U * h));
            for (uint32_t shifted : {0U, prefix}) {
                const uint64_t dy = shifted * 256U * h * 2U;
                const uint64_t end = dy + m * pitch;
                assert(end <= m * h * 2U);
                for (uint32_t i = 0; i < groups; ++i) {
                    const uint64_t first = i * 256U * h * 2U;
                    const uint64_t last = std::min((i + 1U) * 256U, m) * h * 2U;
                    // A shifted hot home deliberately leaves any disjoint
                    // partial suffix to its normal post-dY row-first drain.
                    const bool early = FlexDxAliasFree(m, h, i, shifted, packed);
                    assert(!early || last <= dy || first >= end);
                    assert(early == (shifted ? last <= dy : first >= end));
                }
            }
        }
    }
}

// Simulate a slow head, then progressively unblock it. Check both the
// hot-home order and the staggered peer order on odd and even group counts.
void CheckDxWindow()
{
    for (uint32_t groups = 1; groups <= 305; ++groups) {
        for (uint32_t rank = 0; rank < 32; ++rank) {
            for (bool hot : {false, true}) {
                FlexDxWindow cursor;
                std::vector<bool> sent(groups);
                uint32_t head = 0;
                for (uint32_t iter = 0; iter < groups; ++iter) {
                    const uint32_t start = (rank + iter) % FlexDxWindow::depth;
                    for (uint32_t j = 0; j < FlexDxWindow::depth; ++j) {
                        const uint32_t i = (start + j) % FlexDxWindow::depth;
                        if (head + i >= groups || cursor.Done(i)) continue;
                        const auto tile = FlexDxWindow::Tile(head + i, groups, rank, hot);
                        assert(tile < groups && !sent[tile]);
                        sent[tile] = true;
                        cursor.Retire(head, i);
                        break;
                    }
                    assert(head == groups || !cursor.Done(0));
                }
                assert(head == groups && !cursor.sent);
            }
        }
    }
}

void CheckDpPages()
{
    std::mt19937 rng(20261214);
    for (uint32_t i = 0; i < 1200; ++i) {
        const uint32_t total = i < 32 ? i : rng() % 78081U;
        const uint32_t home = i % 7 == 0 ? 0 : i % 5 == 0 ? total : rng() % (total + 1U);
        std::vector<bool> seen(total);
        uint32_t hits = 0;
        for (uint32_t worker = 0; worker < FlexDpPages::workers; ++worker) {
            FlexDpPages pages;
            pages.Init(home);
            const uint32_t offset = worker * DpUb::batch;
            const auto visit = [&](uint32_t row) {
                assert(row % 256U == offset);
                for (uint32_t r = row; r < std::min(row + DpUb::batch, total); ++r) {
                    assert(!seen[r]);
                    seen[r] = true;
                    ++hits;
                }
            };
            for (uint32_t count = rng() % 80U; count; --count) {
                const auto first = pages.Candidate(home, total);
                if (first == UINT32_MAX) break;
                const auto end = first + FlexDpPages::rows;
                assert(first % 1024U == 0 && end <= total && (end <= home || first >= home));
                for (uint32_t row = first + offset; row < end; row += 256U) visit(row);
                pages.Commit(first);
            }
            // AIV1 starts with no private cursor. AIV0 publishes only a
            // completed prefix, even when its partner asks during a page.
            FlexDpPages partner;
            assert(pages.Release() > 0);
            partner.Resume(home, total, pages.Release());
            assert(partner.homeNext == pages.homeNext && partner.guestFirst == pages.guestFirst &&
                   partner.guestNext == pages.guestNext);
            for (uint32_t row = partner.TailRow(0) + offset; row < total; row = partner.TailRow(row + 256U))
                visit(row);
        }
        assert(hits == total);
    }
}

void CheckOwnerFold()
{
    using namespace MegaMoeBalance;
    static_assert(OwnerReplyFor(true, false) == AssistSum);
    static_assert(OwnerReplyFor(false, false) == OwnerComplete);
    static_assert(OwnerReplyFor(true, true) == AssistSum);
    static_assert(OwnerReplyFor(false, true) == OwnerBusy);
    constexpr uint32_t groups = 32, workers = 2 * groups;
    // Sweep different late groups, including no late or all late. A mixed
    // 32/64 assignment can cover dX yet duplicate or omit a dP byte stripe.
    for (uint32_t tokens : {0U, 1U, 31U, 32U, 33U, 63U, 65U, 4095U, 4096U, 4097U}) {
        const uint32_t bytes = tokens * 8U * 2U;
        const uint32_t stripe = (bytes + workers * 32U - 1U) / (workers * 32U) * 32U;
        for (uint32_t late = 0; late <= groups; ++late) {
            std::vector<uint8_t> dx(tokens), dp(bytes);
            const auto fold = [&](uint32_t worker) {
                // Model the two complete-token slots, including the second
                // invocation on AIV1 when the owner misses its handoff.
                constexpr uint32_t slotBytes = 120U * 1024U, hidden = 3584, topk = 8;
                static_assert((topk + 3U) * hidden * sizeof(uint16_t) <= slotBytes);
                uint32_t slots[2] = {UINT32_MAX, UINT32_MAX};
                if (worker < tokens) slots[0] = worker;
                uint32_t slot = 0;
                for (uint32_t t = worker; t < tokens; t += workers, slot ^= 1U) {
                    if (t + workers < tokens) {
                        assert(slots[slot ^ 1U] == UINT32_MAX);
                        slots[slot ^ 1U] = t + workers;
                    }
                    assert(slots[slot] == t && !dx[t]++);
                    slots[slot] = UINT32_MAX;
                }
                assert(slots[0] == UINT32_MAX && slots[1] == UINT32_MAX);
                for (uint32_t b = worker * stripe; b < std::min(bytes, (worker + 1U) * stripe); ++b)
                    assert(!dp[b]++);
            };
            for (uint32_t g = 0; g < groups; ++g) {
                const bool requestBeforeDone = (g * 13U + 5U) % groups < late;
                const int32_t reply = requestBeforeDone ? OwnerReplyFor(g % 2U, true) : OwnerComplete;
                fold(g);  // AIV1
                if (reply == OwnerComplete) fold(g + groups);  // AIV0
                if (reply == OwnerBusy || reply == AssistSum) fold(g + groups);  // AIV1 fallback
            }
            assert(std::count(dx.begin(), dx.end(), 1) == tokens);
            assert(std::count(dp.begin(), dp.end(), 1) == bytes);
        }
    }
}

void CheckHandoff()
{
    constexpr uint32_t workers = 32;
    for (uint32_t limit : {1U, 31U, 32U, 33U, 196U, 392U}) {
        for (uint32_t worker = 0; worker < workers; ++worker) {
            for (uint32_t head = worker; head <= limit + workers; head += workers) {
                // The head is the oldest hole. All other eight-bit completion
                // patterns must stay with the original lane after splitting.
                for (uint32_t mask = 0; mask < 256U; mask += 2U) {
                    const auto mid = MegaMoeBalance::OwnerAssistCut(head, limit, mask, workers);
                    assert(mid == limit || (mid > head && mid < limit && mid % workers == worker));
                    for (uint32_t bit = 1; bit < 8; ++bit) {
                        const auto tile = head + bit * workers;
                        if ((mask & (1U << bit)) && tile < limit) assert(tile < mid);
                    }
                    if (head == worker && limit == 196U && mask == 0) assert(mid < limit);
                }
            }
        }
    }
}
}  // namespace

int main()
{
    CheckDxAliasing();
    CheckDxWindow();
    CheckDpPages();
    CheckOwnerFold();
    CheckHandoff();
    std::cout << "Flex backward alias, lookahead, page and handoff tests passed\n";
}
