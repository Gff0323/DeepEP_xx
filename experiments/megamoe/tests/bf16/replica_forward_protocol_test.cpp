// Copyright (c) 2026, DeepEP contributors.

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_replica_forward.hpp"

using namespace MegaMoeReplicaForward;

// An adversarial, asynchronous producer schedule must never publish a whole
// matrix before every byte range has one producer, including zero-work
// producers. Ring credits are deliberately absent: copy progress must not
// depend on the AIC consuming the X slot whose weight it is waiting for.
static void CheckCopyProgress(uint32_t workers, uint32_t first, uint32_t hidden, uint32_t ffn)
{
    constexpr uint32_t slots = 5, home = 2;
    const int32_t map[slots] = {0, 1, 7, -1, 4};
    std::vector<CopyCursor> cursors;
    for (uint32_t worker = 0; worker < workers; ++worker)
        cursors.emplace_back(slots, first, worker, workers, hidden, ffn);
    std::vector<std::vector<uint8_t>> written(2 * slots), ready(2 * slots);
    uint64_t budget = 2 * slots * workers;
    for (uint32_t matrix = 0; matrix < 2; ++matrix) {
        const uint64_t elements = uint64_t(hidden) * ffn * (matrix == 0 ? 2 : 1);
        const uint64_t chunks = (elements + kCopyElements - 1) / kCopyElements;
        for (uint32_t slot = 0; slot < slots; ++slot) {
            written[matrix * slots + slot].assign(chunks, 0);
            ready[matrix * slots + slot].assign(workers, 0);
            if (slot >= home && map[slot] >= 0) budget += chunks;
        }
    }
    std::mt19937 rng(20261201U + first + workers);
    uint64_t steps = 0;
    while (std::any_of(cursors.begin(), cursors.end(), [](const auto& c) { return c.Pending(); })) {
        const uint32_t worker = rng() % workers;
        auto& cursor = cursors[worker];
        if (!cursor.Pending()) continue;
        assert(++steps <= budget);
        const uint32_t slot = cursor.Slot(), matrix = cursor.Matrix(), key = matrix * slots + slot;
        if (slot < home || map[slot] < 0) {
            cursor.AdvanceMatrix();
            continue;
        }
        if (cursor.Count()) {
            assert(cursor.Count() <= kCopyElements);
            assert(cursor.offset + cursor.Count() <= cursor.Elements());
            assert(cursor.offset / kCopyElements % workers == worker);
            assert(++written[key][cursor.offset / kCopyElements] == 1);
            cursor.AdvanceChunk();
        }
        if (!cursor.Count()) {
            assert(ready[key][worker] == 0);
            ready[key][worker] = 1;
            cursor.AdvanceMatrix();
            if (std::all_of(ready[key].begin(), ready[key].end(), [](auto flag) { return flag == 1; }))
                assert(std::all_of(written[key].begin(), written[key].end(), [](auto count) { return count == 1; }));
        }
    }
    for (uint32_t matrix = 0; matrix < 2; ++matrix) {
        for (uint32_t slot = home; slot < slots; ++slot) {
            if (map[slot] < 0) continue;
            const uint32_t key = matrix * slots + slot;
            assert(std::all_of(ready[key].begin(), ready[key].end(), [](auto flag) { return flag == 1; }));
            assert(std::all_of(written[key].begin(), written[key].end(), [](auto count) { return count == 1; }));
        }
    }
}

int main()
{
    static_assert(CopyUbBase(7168) == 60 * 1024);
    static_assert(ScratchFits(7168, 8, 64));
    static_assert(!ScratchFits(7168, 384, 64));
    static_assert(!ScratchFits(7168, 512, 64));  // MetadataUbBase subtraction must not wrap open the gate.
    static_assert(MegaMoeBF16Impl::Wave::ScratchFits(29952, 8, 64));
    static_assert(!ScratchFits(29952, 8, 64));   // Original buffers fit, but the extra copy buffer does not.
    for (uint32_t workers : {1U, 2U, 7U, 36U}) {
        for (uint32_t first : {0U, 2U, 4U}) {
            CheckCopyProgress(workers, first, 256, 256);
            CheckCopyProgress(workers, first, 7168, 2048);
            CheckCopyProgress(workers, first, 257, 263);  // Uneven chunk tail for the generic cursor.
        }
    }
    CopyCursor empty(0, 0, 0, 0, 0, 0);
    assert(!empty.Pending());
    std::cout << "PASS replica copy: disjoint coverage, publication, rotation and bounded progress\n";
}
