// Run the actual GradientTiles::SumTile code with synchronous C++ memory
// operations. These checks cover arithmetic, layout, DMA shapes and event
// balance. They do not emulate device asynchronous execution or latency.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
#define __NPU_DEVICE__ 1
#define __host_aicore__
#define __aicore__
#define __gm__
using GM_ADDR = uint8_t*;
struct MegaMoeTrainTimerDevice {};
namespace MegaMoeTrainTimer { enum DynamicTimingType { AIV_BW_OWNER_DW1_SUM, AIV_BW_OWNER_DW2_SUM }; }
struct MegaMoeTrainTimerTileScope {
    template<class... A> MegaMoeTrainTimerTileScope(A...) {}
};

namespace AscendC {
using bfloat16_t = uint16_t;
constexpr int EVENT_ID0 = 0, EVENT_ID1 = 1, PIPE_V = 2;
enum class MemDsbT { ALL };
enum class HardEvent { FIX_S, V_MTE2, MTE2_V, V_MTE3, MTE3_V, MTE3_MTE2, MTE3_S };
enum class TPosition { VECCALC };
enum class CacheMode { CACHE_MODE_NORMAL, CACHE_MODE_DISABLE };
enum class RoundMode { CAST_NONE, CAST_RINT };
bool live[7][2]{};
std::vector<HardEvent> events;
template<HardEvent e> void SetFlag(int id) { assert(!live[int(e)][id]); live[int(e)][id] = true; }
template<HardEvent e> void WaitFlag(int id) {
    assert(live[int(e)][id]); live[int(e)][id] = false; events.push_back(e);
}
template<MemDsbT> void DataSyncBarrier() {}
template<int> void PipeBarrier() {}
template<class T> T ReadGmByPassDCache(T* p) { return *p; }
template<class T, class U> void WriteGmByPassDCache(T* p, U v) { *p = v; }
uint64_t GetSystemCycle() { static uint64_t n; return n++; }

alignas(64) uint8_t ub[192*1024];
template<class T> struct LocalTensor {
    T* p;
    uint32_t n;
    LocalTensor(TPosition, uint32_t off, uint32_t len) : p(reinterpret_cast<T*>(ub+off)), n(len) {
        assert(off % 32 == 0 && off + len*sizeof(T) <= sizeof(ub));
    }
    LocalTensor operator[](uint32_t i) const {
        assert(i < n);
        auto out = *this; out.p += i; out.n -= i;
        return out;
    }
};
template<class T> struct GlobalTensor {
    T* p;
    void SetGlobalBuffer(T* ptr) { p = ptr; }
    void SetL2CacheHint(CacheMode) {}
    T GetValue(int i) { return p[i]; }
};
struct DataCopyExtParams { uint32_t count, len, srcGap, dstGap, pad; };
template<class T> struct DataCopyPadExtParams { bool enable; int a,b,c; };
std::vector<uint32_t> loads, stores;
template<class T> void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyExtParams cp,
                                   DataCopyPadExtParams<T>) {
    assert(cp.dstGap == 0 && cp.count * cp.len <= dst.n * sizeof(T));
    loads.push_back(cp.count);
    for (uint32_t i = 0; i < cp.count; ++i)
        std::memcpy(dst.p + i*cp.len/sizeof(T), src.p + i*(cp.len+cp.srcGap)/sizeof(T), cp.len);
}
template<class T> void DataCopyPad(GlobalTensor<T> dst, LocalTensor<T> src, DataCopyExtParams cp) {
    assert(cp.srcGap == 0 && cp.count * cp.len <= src.n * sizeof(T));
    stores.push_back(cp.count);
    for (uint32_t i = 0; i < cp.count; ++i)
        std::memcpy(dst.p + i*(cp.len+cp.dstGap)/sizeof(T), src.p + i*cp.len/sizeof(T), cp.len);
}
uint32_t packedLoads = 0;
void DataCopy(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src, uint32_t n) {
    assert(n <= dst.n && (n == 32 * 256 || n == 64 * 256 || n == 128 * 256));
    loads.push_back(n / 256); ++packedLoads;
    std::memcpy(dst.p, src.p, n * sizeof(bfloat16_t));
}
void DataCopy(LocalTensor<float>, GlobalTensor<float>, uint32_t) { assert(false); }
void Duplicate(LocalTensor<float> dst, float f, uint32_t n) {
    assert(n <= dst.n); std::fill_n(dst.p, n, f);
}
float expand(uint16_t v) {
    uint32_t x = uint32_t(v) << 16;
    float f; std::memcpy(&f, &x, sizeof(f)); return f;
}
uint16_t roundBf16(float f) {
    uint32_t x; std::memcpy(&x, &f, sizeof(f));
    return uint16_t((x + 0x7fffU + ((x >> 16) & 1U)) >> 16);
}
void Cast(LocalTensor<float> dst, LocalTensor<uint16_t> src, RoundMode mode, uint32_t n) {
    assert(mode == RoundMode::CAST_NONE && n <= dst.n && n <= src.n);
    for (uint32_t i = 0; i < n; ++i) dst.p[i] = expand(src.p[i]);
}
void Cast(LocalTensor<uint16_t> dst, LocalTensor<float> src, RoundMode mode, uint32_t n) {
    assert(mode == RoundMode::CAST_RINT && n <= dst.n && n <= src.n);
    for (uint32_t i = 0; i < n; ++i) dst.p[i] = roundBf16(src.p[i]);
}
void Add(LocalTensor<float> dst, LocalTensor<float> a, LocalTensor<float> b, uint32_t n) {
    assert(n <= dst.n && n <= a.n && n <= b.n);
    for (uint32_t i = 0; i < n; ++i) dst.p[i] = a.p[i] + b.p[i];
}
} // namespace AscendC

#include "kernels/mega_moe/common/mega_moe_gradient_tiles.hpp"
#include "kernels/mega_moe/common/mega_moe_weight_swizzle.hpp"

void checkSettings()
{
    using namespace MegaMoeBalance;
    int32_t map[32 * 16]{};
    GM_ADDR windows[32];
    std::fill_n(windows, 32, reinterpret_cast<GM_ADDR>(map));
    for (bool fp32 : {false, true}) for (bool transpose : {false, true})
    for (bool packed : {false, true}) for (uint32_t h : {3520U, 3584U}) for (uint32_t f : {1728U, 1792U}) {
        GradientTiles tiles{};
        tiles.Init(windows[0], 0, 8, windows, 0, 32, 16, h, f, true, fp32, transpose, packed);
        assert(tiles.packedPartials == ((packed || fp32) && !transpose && h == 3584U && f == 1792U));
        const WindowLayout layout(32, h, f, 8, 8);
        assert(tiles.partialOffset[0] == layout.grad1Offset && tiles.partialOffset[1] == layout.grad2Offset);
        const uint64_t plane = uint64_t(h) * f * tiles.ElementBytes();
        assert(layout.grad1Offset + 8 * 2 * plane <= layout.grad2Offset);
        assert(layout.grad2Offset + 8 * plane <= layout.totalBytes);
    }
}

// Emulate full 256x256 FIX writes in scheduler order, then read every 128-row
// ready half in strips. Each worker may borrow individual jobs before its
// persistent range. The destination is determined by coordinates alone.
void checkPackedReads(uint32_t rows, uint32_t cols)
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    const uint32_t ms = rows / 256, ns = cols / 256;
    std::vector<uint16_t> plane(rows * cols);
    auto sample = [](uint32_t r, uint32_t c) { return uint16_t((r * 40503U) ^ (c * 317U)); };
    for (uint32_t variant = 0; variant < 8; ++variant) {
        std::vector<uint8_t> hits(ms * ns);
        for (uint32_t lane = 0; lane < 32; ++lane) {
            for (uint32_t job = lane; job < ms * ns; job += 32) {
                const auto c = MegaMoeTrainW8A8::SwizzleWeightTile(job, ms, ns, variant < 4 ? 4 : 8,
                                                                  variant & 1, variant & 2);
                const uint32_t block = c.m * ns + c.n;
                assert(c.m < ms && c.n < ns);
                ++hits[block];
                assert(hits[block] == 1);
                if (variant == 0) {
                    for (uint32_t r = 0; r < 256; ++r) for (uint32_t i = 0; i < 256; ++i)
                        plane[(block * 256 + r) * 256 + i] = sample(c.m * 256 + r, c.n * 256 + i);
                }
            }
        }
        for (auto n : hits) assert(n == 1U);
    }
    GradientTiles tiles{};
    tiles.packedPartials = true;
    auto* src = reinterpret_cast<GM_ADDR>(plane.data());
    for (uint32_t r = 0; r < rows; r += 128) for (uint32_t c = 0; c < cols; c += 256) {
        assert(GradientTileIndex(r, c, cols) == uint64_t(r / 128) * ns + c / 256);
        for (uint32_t strip : {32U, 64U, 128U}) for (uint32_t d = 0; d < 128; d += strip) {
            LocalTensor<uint16_t> dst(TPosition::VECCALC, 0, strip * 256);
            if (strip == 32) tiles.CopyBf16Partial<32>(dst, src, r + d, c, cols);
            if (strip == 64) tiles.CopyBf16Partial<64>(dst, src, r + d, c, cols);
            if (strip == 128) tiles.CopyBf16Partial<128>(dst, src, r + d, c, cols);
            for (uint32_t i = 0; i < strip; ++i) for (uint32_t j = 0; j < 256; ++j)
                assert(dst.p[i * 256 + j] == sample(r + d + i, c + j));
        }
    }
}

int main()
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    checkSettings();
    checkPackedReads(3584, 3584);
    checkPackedReads(3584, 1792);
    for (uint32_t matrix : {0U, 1U}) {
        const uint32_t cols = matrix ? 1792U : 3584U;
        const uint32_t row = 128, col = cols - 256, size = (row + 129)*cols;
        std::vector<uint16_t> src(size), second(size), local(size);
        for (uint32_t i = 0; i < size; ++i) {
            src[i] = i%17 ? roundBf16((float(i%251)-125.0f)/19.0f) : 0x8000;
            second[i] = roundBf16((float(i%239)-119.0f)/127.0f);
            local[i] = roundBf16((float(i%347)-173.0f)/31.0f);
        }
        GradientTiles tiles{};
        tiles.slots = 16; tiles.home = 8;
        std::vector<uint16_t> packedSrc(size), packedSecond(size);
        for (uint32_t r = 0; r < 256; ++r) for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t off = ((c / 256) * 256 + r) * 256 + c % 256;
            packedSrc[off] = src[r * cols + c];
            packedSecond[off] = second[r * cols + c];
        }
        GradientTiles::Contributors contributors{};
        contributors.ids.Set(2, 6*16+8);
        contributors.ids.Set(3, 22*16+8);
        contributors.offsets[5] = 2;
        for (bool localActive : {false, true}) for (uint32_t copies = 0; copies <= 2; ++copies) {
            contributors.offsets[6] = 2 + copies;
            auto expected = local;
            for (uint32_t r = row; r < row+128; ++r) for (uint32_t c = col; c < col+256; ++c) {
                const auto i = r*cols+c;
                float v = localActive ? expand(local[i]) : 0.0f;
                if (copies) v += expand(src[i]);
                if (copies > 1) v += expand(second[i]);
                expected[i] = roundBf16(v);
            }
            for (bool packed : {false, true}) for (bool prefetch : {false, true}) for (bool enabled : {false, true}) {
                std::memset(ub, 0xa5, sizeof(ub));
                loads.clear(); stores.clear(); events.clear();
                packedLoads = 0;
                tiles.packedPartials = packed;
                tiles.regions[6] = reinterpret_cast<GM_ADDR>(packed ? packedSrc.data() : src.data());
                tiles.regions[22] = reinterpret_cast<GM_ADDR>(packed ? packedSecond.data() : second.data());
                tiles.singleRemoteBf16 = enabled;
                tiles.prefetchRemote = prefetch;
                auto output = local;
                tiles.SumTile(contributors, 5, localActive, matrix,
                              reinterpret_cast<GM_ADDR>(output.data()), row, col, cols);
                assert(output == expected);
                for (auto& pair : live) assert(!pair[0] && !pair[1]);
                const bool one = enabled && prefetch && copies == 1;
                const uint32_t rows = one ? 128 : prefetch ? 64 : 32;
                assert(stores == std::vector<uint32_t>(128/rows, rows));
                assert(loads == std::vector<uint32_t>((copies+localActive)*128/rows, rows));
                assert(packedLoads == (packed ? copies * 128 / rows : 0U));
                if (one) {
                    using E = HardEvent;
                    const std::vector<E> order{E::V_MTE2, E::MTE2_V, E::V_MTE3,
                                               E::MTE3_V, E::MTE3_MTE2, E::MTE3_S};
                    assert(events == order);
                }
            }
        }
    }
}
