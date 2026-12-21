"""Exercise training transport and scheduling policies without an NPU or a PyTorch installation."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("udma", [False, True])
def test_training_udma_policy(tmp_path, udma):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None and os.name != "nt":
        pytest.skip("C++17 compiler is required")
    # Substitute just the exception macro. The policy and device-side predicates are real headers.
    check = tmp_path / "c10/util/Exception.h"
    check.parent.mkdir(parents=True)
    check.write_text(
        "#include <stdexcept>\n"
        "#define TORCH_CHECK(ok, msg, ...) do { if (!(ok)) throw std::runtime_error(msg); } while (false)\n"
    )
    source = tmp_path / "policy.cpp"
    source.write_text(
        r'''
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include "w8a8_udma_policy.hpp"
#include "kernels/mega_moe/common/mega_moe_udma_qp.hpp"
#include "kernels/mega_moe/stage/mega_moe_staged_wave_backward.hpp"
#define __aicore__
#include "kernels/mega_moe/common/mega_moe_replay_peer_range.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_wgrad_schedule.hpp"
#undef __aicore__
#include <algorithm>
#include <cassert>
#include <vector>

struct Backward {
    uint32_t udmaStages, world = 32, ranksPerNode = 8;
    uint64_t dispatchQpPlan = 0;
};

// Exercise the actual replay and dY team iterators on an expert with holes,
// partial final tiles, a peer exceeding both replay windows, and uneven tails.
void checkRows(const Backward& a) {
    using namespace MegaMoeTransport;
    using namespace MegaMoeImpl;
    constexpr uint32_t workers = 32;
    constexpr uint32_t sizes[] = {0, 639, 1, 127, 129, 0, 1025, 255};
    std::vector<uint32_t> prefix(1, 0);
    for (uint32_t p = 0; p < a.world; ++p) prefix.push_back(prefix.back() + sizes[p % 8]);
    const uint32_t rows = prefix.back() - 3;  // clip the last peer
    prefix.back() = rows;
    StagedBackwardWavePlan<256> plan(rows, 1792, workers, prefix[3], 3, 2);
    std::vector<uint32_t> x(rows), dy(rows), ready(plan.tiles);
    const auto boundary = [&](uint32_t p) { return prefix[p]; };
    const auto receive = [&](uint32_t first, uint32_t count) {
        for (uint32_t i = first; i < first + count; ++i) {
            assert(i < rows && !dy[i]);
            dy[i]++;
            ready[i / 256]++;
        }
    };
    for (uint32_t w = 0; w < workers; ++w) {
        const auto replay = [&](const auto& visit) {
            VisitReplayPeerRanges(a.world, W8A8GetSourceWorker(a, w, workers, BackwardRedispatch),
                                  workers, boundary, visit);
        };
        uint32_t pending = a.world, next = 0;
        replay([&](uint32_t p, uint32_t first, uint32_t end) {
            if (pending != a.world) return;
            pending = p;
            next = std::min(first + 128U, end);
            for (uint32_t i = first; i < next; ++i) ++x[i];
        });
        replay([&](uint32_t p, uint32_t first, uint32_t end) {
            assert(prefix[p] <= first && first < end && end <= prefix[p + 1]);
            if (pending == p) first = next;
            for (uint32_t start = first; start < end; start += 256)
                for (uint32_t i = start; i < std::min(start + 256, end); ++i) ++x[i];
        });
        const uint32_t logical = W8A8GetSourceWorker(a, w, workers, BackwardDispatch);
        if (a.world <= workers) {
            const uint32_t parts = workers / a.world;
            const uint32_t p = logical / parts;
            const auto band = GetBalancedTokenRange(prefix[p+1] - prefix[p], logical % parts, parts);
            receive(prefix[p] + band.start, band.count);
        } else {
            plan.ForEach(logical, [&](uint32_t row, uint32_t extent, uint32_t member, uint32_t owners) {
                const auto band = GetBalancedTokenRange(extent, member, owners);
                receive(row + band.start, band.count);
            });
        }
    }
    for (uint32_t i = 0; i < rows; ++i) assert(x[i] == 1 && dy[i] == 1);
    for (uint32_t t = 0; t < plan.tiles; ++t) assert(ready[t] == std::min(256U, rows - 256U * t));
}

// The same weight-gradient schedules are used with and without UDMA.
void checkWeightGradSchedule() {
    using namespace MegaMoeTrainW8A8;
    // MX K tails of 64, 128 and 192 include the new scale block after K4096.
    for (uint32_t k : {64U, 128U, 192U, 256U, 4032U, 4096U, 4160U, 4224U, 4288U}) {
        assert(UseDualNWeightTile(256, 256, k));
        assert(UseDualNWeightTile(256, 128, k));
        assert(!UseDualNWeightTile(128, 256, k));
        assert(!UseDualNWeightTile(256, 64, k));
        assert(!UseDualNWeightTile(256, 256, k - 32));
    }
    assert(!UseDualNWeightTile(256, 256, 0));

    // dW1 cycles through active experts only. A missing expert can change
    // the phase even when the nominal expert count stays the same.
    assert(Dw1RotationPhase(196, 8, 32) == 0);
    assert(Dw1RotationPhase(196, 7, 32) == 16);
    assert(Dw1RotationPhase(504, 6, 32) == 16);
    assert(Dw1RotationPhase(504, 3, 32) == 16);
    assert(SharedDw1SplitTail(98, 196, 32) == 6);
    assert(SharedDw1SplitTail(252, 504, 32) == 0);
    assert(SharedDw1SplitTail(3, 6, 32) == 0);
    for (uint32_t cores : {16U, 24U, 32U}) {
        for (uint32_t jobs = 1; jobs <= 256; ++jobs) {
            const uint32_t tiles = 2 * jobs;
            const uint32_t split = SharedDw1SplitTail(jobs, tiles, cores);
            const uint32_t tail = (jobs + tiles) % cores;
            if (split) {
                assert(split == tail && split <= tiles && 2 * split <= cores);
                std::vector<int> halves(2 * tiles);
                for (uint32_t core = 0; core < cores; ++core) {
                    const uint32_t first = (core + cores - jobs % cores) % cores;
                    for (uint32_t j = first; j < tiles + split; j += cores) {
                        if (j < tiles - split) {
                            ++halves[2 * j];
                            ++halves[2 * j + 1];
                        } else {
                            ++halves[tiles - split + j];
                        }
                    }
                }
                assert(std::all_of(halves.begin(), halves.end(), [](int n) { return n == 1; }));
            }
            for (uint32_t active = 0; active <= 16; ++active) {
                const auto phase = Dw1RotationPhase(tiles, active, cores);
                if (phase != cores / 2) assert(phase == 0 && (tiles * active) % cores == 0);
            }
        }
    }
}

void checkDw2Tail() {
    const auto split = [](uint32_t jobs, const std::vector<uint32_t>& rows) {
        const auto active = std::count_if(rows.begin(), rows.end(), [](uint32_t n) { return n != 0; });
        const uint32_t k = (rows.back() + 63U) / 64U * 64U;
        return MegaMoeTrainW8A8::Dw2SplitTail(jobs, 32, active, k, rows.size() - 1,
                                               [&](uint32_t e) { return rows[e]; });
    };
    assert(split(98, std::vector<uint32_t>(8, 4096)) == 16);
    assert(split(98, {4090, 4047, 4070, 4030, 4137, 4122, 4110, 4109}) == 16);
    assert(split(98, {4096, 0, 4096, 4096, 4096, 4096, 4096, 4096}) == 14);
    assert(split(98, {7168, 4096, 4096, 4096, 1024, 4096, 4096, 4096}) == 0);
    assert(split(98, {1985, 4096}) == 4); // K pads to 2048, exactly half.
    assert(split(98, {1984, 4096}) == 0);
    assert(split(252, std::vector<uint32_t>(6, 4096)) == 0); // Local peak would grow.
    assert(split(252, std::vector<uint32_t>(3, 8192)) == 0); // 40 halves exceed 32 cores.
    assert(split(6, {4096, 4096}) == 0); // Would split tiles of a previous expert.
    assert(split(32, {4096}) == 0);
}

void checkTrainingQps() {
    using namespace MegaMoeImpl;
    for (uint32_t ep = 8; ep <= 128; ep += 8) {
        for (uint32_t w = 0; w < 32; ++w) {
            unsigned narrow = 0;
            for (uint32_t rank = 0; rank < 8; ++rank) {
                const auto q = W8A8UdmaQueueForOwner(w, rank, ep, 8, 32);
                const auto bf16 = TrainingUdmaQueueForOwner(w, rank, ep, 8, 32);
                const auto rotated = (w & ~3U) | ((w + 3U - rank % 4U) % 4U);
                assert(bf16 == (ep >= 32 ? rotated : w));
                assert(q == (ep >= 16 ? rotated : w));
                assert(q / 4 == w / 4);
                narrow += q % 4 == 3;
                assert(W8A8UdmaQueueForOwner(w, rank, ep, 4, 32) == w);
                assert(W8A8UdmaQueueForOwner(w, rank, ep, 8, 16) == w);
                assert(W8A8UdmaQueueForOwner(w, rank, ep, 0, 32) == w);
                assert(W8A8UdmaQueueForOwner(w, rank, 36, 8, 32) == w);
                assert(W8A8UdmaQueueForOwner(w, rank, ep, 16, 32) == w);
            }
            if (ep >= 16) assert(narrow == 2);
        }
    }
}

int main(int, char** argv) {
    using namespace MegaMoeTransport;
    checkTrainingQps();
    checkWeightGradSchedule();
    checkDw2Tail();
    assert(IsSmallLocalW8A8Group(4, 8));
    assert(IsSmallLocalW8A8Group(8, 8));
    assert(!IsSmallLocalW8A8Group(8, 4));
    assert(!IsSmallLocalW8A8Group(9, 16));
    assert(!IsSmallLocalW8A8Group(32, 32));
    assert(!IsSmallLocalW8A8Group(32, 8));
    const std::string_view expected = argv[1];
    struct Tiling {
        uint8_t udmaStages;
        bool topkWeightsPrefetch;
        uint32_t mGroupsPerWave = 6, scratchWaveSlots = 0;
        uint32_t bs = 4096, topK = 8, moeExpertPerRank = 8, hiddenDim = 2 * 1792, aicNum = 32, h = 3584;
    };
    auto configure = [](Tiling t) {
        deepep::megamoe::ConfigureW8A8Dispatch(t);
        return t;
    };
    for (uint32_t mask = 0; mask < 256; ++mask) {
        uint8_t stages;
        try {
            stages = deepep::megamoe::W8A8TrainingTransport(mask);
        } catch (const std::runtime_error&) {
            return expected == "error" ? 0 : 1;
        }
        assert(expected != "error");
        const bool tuned = expected != "off";
        const bool scheduled = expected == "on";
        assert(stages == ((mask & 31U) | (tuned ? kW8A8UdmaTuning : 0U) | (scheduled ? kW8A8UdmaSchedule : 0U)));
        assert(UseW8A8UdmaTuning(stages) == tuned);
        assert(UseW8A8UdmaSchedule(stages) == scheduled);
        for (Stage stage : {BackwardRedispatch, BackwardDispatch}) {
            using deepep::megamoe::W8A8MxRowBytes;
            const bool packed = scheduled && (mask & stage);
            assert(W8A8MxRowBytes(stages, stage, 3584, false) == (packed ? 3712U : 0U));
            assert(W8A8MxRowBytes(stages, stage, 7168, false) == (packed ? 7424U : 0U));
            assert(!W8A8MxRowBytes(stages, stage, 3584, true));
            assert(!W8A8MxRowBytes(stages, stage, 1056, false));
            for (uint32_t h = 1024; h <= 8192; h += 64) {
                const uint32_t pitch = W8A8MxRowBytes(stages, stage, h, false);
                if (!packed) {
                    assert(!pitch);
                    continue;
                }
                assert(pitch >= h + h/32 && pitch - h - h/32 < 128 && pitch % 128 == 0);
                assert(pitch <= 2*h);  // Both symmetric source regions and per-expert dY storage.
            }
        }
        for (uint32_t ep : {16U, 32U, 48U, 64U, 128U}) {
            const Backward a{stages, ep};
            if (scheduled && mask == (BackwardDispatch | BackwardRedispatch)) checkRows(a);
            for (Stage stage : {BackwardRedispatch, BackwardDispatch}) {
                const bool swap = scheduled && (mask & stage);
                uint32_t seen = 0;
                for (uint32_t w = 0; w < 32; ++w) {
                    const uint32_t owner = W8A8GetSourceWorker(a, w, 32, stage);
                    assert(owner == (swap ? (w ^ (ep == 16 ? 8U : 4U)) : w));
                    assert(W8A8GetSourceWorker(a, owner, 32, stage) == w);
                    seen |= 1U << owner;
                    const auto qp = [&](uint32_t lane) {
                        return MegaMoeImpl::W8A8UdmaQueueForOwner(lane, 13, ep, 8, 32);
                    };
                    assert(qp(owner) % 4 == qp(w) % 4);
                    for (uint32_t task = w; task < std::max(ep, 32U); task += 32) {
                        const uint32_t parts = ep == 16 ? 2U : 1U;
                        const uint32_t mapped = task - w + owner;
                        assert(mapped % parts == task % parts);
                        assert(mapped / parts == ((task / parts) ^ (swap ? 4U : 0U)));
                    }
                    for (Backward b : {Backward{stages, 8}, Backward{stages, 24}, Backward{stages, 32, 4},
                                       Backward{stages, 32, 8, 1}, Backward{stages, 34}})
                        assert(W8A8GetSourceWorker(b, w, 32, stage) == w);
                }
                assert(seen == 0xffffffffU);
            }
        }
        assert(UseTunedDispatchWindow(Tiling{stages, true}) == (tuned && (mask & ForwardDispatch)));
        assert(!UseTunedDispatchWindow(Tiling{stages, false}));
        const bool wide = scheduled && (mask & ForwardDispatch);
        const uint32_t fixed = scheduled ? 48U : 24U;
        for (uint32_t ep : {16U, 32U, 64U, 128U}) {
            const auto p2 = configure({stages, true, 6, 0, 4096, 8, 256U / ep});
            const auto p1 = configure({stages, true, 4, 0, 4096, 6, 384U / ep, 2 * 2304, 32, 7168});
            const bool join = wide && ep >= 32;
            assert(UsePhasedDispatch(p1) == join && UsePhasedDispatch(p2) == join);
            assert(p2.mGroupsPerWave == (join ? 16U : wide ? 8U : 6U));
            assert(p1.mGroupsPerWave == (join ? 8U : 4U));
            assert(TunedDispatchWindowRows(p2) == (join ? 128U : wide ? 64U : fixed));
            assert(TunedDispatchWindowRows(p1) == (join ? 64U : fixed));
        }
        assert(configure({stages, false}).mGroupsPerWave == 6);
        assert(configure({stages, true, 6, 3}).mGroupsPerWave == 6);  // ring stride fixed at plan time
        assert(configure({stages, true, 6, 0, 4095}).mGroupsPerWave == 6);
        const auto regular = configure({stages, true, 6, 0, 6144});
        assert(regular.mGroupsPerWave == (wide ? 12U : 6U));
        assert(TunedDispatchWindowRows(regular) == (wide ? 96U : fixed));
        const auto eight = configure({stages, true, 8, 3});
        assert(!UsePhasedDispatch(eight) && TunedDispatchWindowRows(eight) == (scheduled ? 64U : 24U));
        const auto natural = configure({stages, true, 16});
        assert(!UsePhasedDispatch(natural));
        assert(TunedDispatchWindowRows(natural) == fixed);
        Tiling extra_round{stages, true};
        extra_round.aicNum = 24;
        assert(configure(extra_round).mGroupsPerWave == 6);
        assert(configure({stages, true, 0}).mGroupsPerWave == 0);
    }
}
'''
    )
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    output = tmp_path / ("policy.exe" if os.name == "nt" else "policy")
    flags = ["-DDEEPEP_MEGAMOE_UDMA"] if udma else []
    if compiler:
        cmd = [compiler, "-std=c++17", *flags, f"-I{tmp_path}", f"-I{csrc}", f"-I{csrc.parents[2]}",
               str(source), "-o", str(output)]
    else:
        scripts = sorted(Path(os.environ["ProgramFiles"]).glob("Microsoft Visual Studio/*/*/VC/Auxiliary/Build/vcvars64.bat"))
        if not scripts and not shutil.which("cl"):
            pytest.skip("C++17 compiler is required")
        init = "" if shutil.which("cl") else f'call "{scripts[-1]}" >nul || exit /b 1\n'
        (tmp_path / "build.cmd").write_text(
            init + f'cl /nologo /std:c++17 /utf-8 /O2 /EHsc {" ".join(flags)} /I. /I"{csrc}" '
            f'/I"{csrc.parents[2]}" policy.cpp /Fe:policy.exe\n'
        )
        cmd = ["cmd.exe", "/d", "/c", "build.cmd"]
    subprocess.run(cmd, cwd=tmp_path, check=True, timeout=90)
    tuning = "DEEPEP_MEGAMOE_W8A8_UDMA_TUNING"
    schedule = "DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE"
    for mode in (None, "auto", "1", "0", "bad"):
        for policy in (None, "1", "0", "bad"):
            env = os.environ.copy()
            for key, value in ((tuning, mode), (schedule, policy)):
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
            if not udma:
                expected = "off"
            elif mode in ("auto", "bad") or policy == "bad":
                expected = "error"
            elif mode == "0":
                expected = "off"
            else:
                expected = "legacy" if policy == "0" else "on"
            subprocess.run([str(output), expected], env=env, check=True, timeout=10)
