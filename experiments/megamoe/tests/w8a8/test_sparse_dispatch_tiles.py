"""Exercise production sparse span splitting and ready publication without CANN."""

from pathlib import Path
import os
import shutil
import subprocess

import pytest


def test_sparse_dispatch_long_unaligned_turn(tmp_path):
    root = Path(__file__).resolve().parents[2] / "csrc"
    header = (root / "kernels/mega_moe/stage/mega_moe_token_dispatch.hpp").read_text(encoding="utf-8")
    start = header.index("DispatchRouteBatch batch{};", header.index("void DispatchSparseExpertSlice("))
    end = header.index("const bool usePeerBalanced", start)
    (tmp_path / "span.inc").write_text(header[start:end], encoding="utf-8")
    source = r"""
#include <cassert>
#include <vector>
#include "kernels/common/mega_moe_wave_math.hpp"
#include "runtime/megamoe_udma_plan.hpp"
using namespace MegaMoeImpl;
using U = uint32_t;
#define __aicore__
#define __gm__
constexpr U PipelineTileM = 256, INT_CACHELINE = 8, SYNC_EVENT_ID5 = 5;
constexpr U expertIdx = 0, expertGlobalRowBegin = 0, rpn = 8, workers = 32, sparseLanes = 4;
constexpr U context = 0, winRankAddr = 0, scratch = 0;
struct { U rankId = 0, worldSize = 16; } common;
struct { U dispatchFlagSlotCountPerExpert = 0; } syncLayout;
struct { struct { int32_t* flagDispatchToGmm1Ptr; } workspaceInfo; } params;
using ActivationType = int;
using QuantScaleType = int;
constexpr bool TopkWeightsPrefetch = true;
struct DispatchRouteBatch {};
struct DispatchCopyProgress {};
std::vector<int32_t> counts;
std::vector<U> copied;
U queued, currentTile, phase, publications;
template<class, class, bool, class... Args>
void DispatchRankTokens(U, decltype(common), decltype(params), U, U, U, int32_t, U, int32_t row,
                        int32_t first, int32_t end, Args&&...) {
    assert(phase == 0 && first < end);
    assert(!queued || currentTile == U(row) / PipelineTileM);
    currentTile = U(row) / PipelineTileM;
    for (; first < end; ++first, ++row) {
        assert(U(row) / PipelineTileM == currentTile);
        assert(first == row + 17 && ++copied.at(row) == 1);
        ++queued;
    }
}
template<class, class, bool, class... Args> void FlushDispatchRouteBatch(Args&&...) {
    assert(queued && phase == 0); phase = 1;
}
template<class, class, bool, class... Args> void DrainDispatchCopyBuffers(Args&&...) {
    assert(phase == 1); phase = 2;
}
namespace AscendC {
enum class HardEvent { MTE3_S };
enum class MemDsbT { ALL };
template<MemDsbT> void DataSyncBarrier() {
    assert(phase == 3 || phase == 5); phase = phase == 3 ? 4 : 0;
}
void AtomicAdd(int32_t* ptr, int32_t rows) {
    assert(phase == 4 && U(rows) == queued);
    assert(ptr == &counts.at(currentTile * INT_CACHELINE));
    *ptr += rows;
    ++publications;
    queued = 0; phase = 5;
}
}
template<AscendC::HardEvent, U> void SyncFuncStatic() { assert(phase == 2); phase = 3; }
void run(U offset, U n, U peer, U rotation) {
    const U limit = offset + n;
    counts.assign((limit / PipelineTileM + 1) * INT_CACHELINE, 0);
    copied.assign(limit, 0);
    params.workspaceInfo.flagDispatchToGmm1Ptr = counts.data();
    for (U owner = 0; owner < workers; ++owner) {
        const U qp = owner, lanePhase = rotation;
        publications = 0;
#include "span.inc"
        handleSpan(peer, offset, offset + 17, n);
        flushAndPublish();
        U lane = owner;
        bool active = peer == common.rankId || MegaMoeUdmaPlan::TokenPeerLane(
            common.rankId, peer, qp, common.worldSize, rpn, workers, sparseLanes, lane);
        if (active) {
            const auto part = peer == common.rankId ? GetBalancedTokenRange(n, owner, workers)
                                                    : GetBalancedTokenRange(n, (lane + rotation) % 4, 4);
            const U start = offset + part.start;
            assert(publications == (part.count ? (start + part.count - 1) / PipelineTileM - start / PipelineTileM + 1 : 0));
        } else assert(!publications);
        assert(phase == 0 && queued == 0);
    }
    for (U r = 0; r < limit; ++r) {
        assert(copied.at(r) == (r >= offset));
        counts.at((r / PipelineTileM) * INT_CACHELINE) -= copied.at(r);
    }
    for (auto v : counts) assert(!v);
}
int main() {
    for (U offset : {0U, 1U, 255U, 256U, 511U})
        for (U n : {0U, 1U, 31U, 255U, 256U, 257U, 32768U, 32769U, 131073U})
            for (U rotation = 0; rotation < 4; ++rotation)
                run(offset, n, 8U, rotation);
    run(255U, 32 * 33 * PipelineTileM + 7, 0U, 0U);
}
"""
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("Need a C++17 compiler")
    src_file = tmp_path / "sparse_tiles.cpp"
    src_file.write_text(source, encoding="utf-8")
    exe = tmp_path / ("sparse_tiles.exe" if os.name == "nt" else "sparse_tiles")
    cmd = [compiler] if compiler else [zig, "c++"]
    repo = Path(__file__).resolve().parents[4]
    subprocess.run([*cmd, "-std=c++17", "-O2", "-UNDEBUG", f"-I{tmp_path}", f"-I{repo / 'csrc'}",
                    str(src_file), "-o", str(exe)], check=True, timeout=120)
    subprocess.run([str(exe)], check=True, timeout=15)
