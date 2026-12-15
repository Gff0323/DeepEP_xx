// Run the actual packed-reduction and final-handshake branch on the host.
// Model per-worker GM windows, typed hard-event credits and BF16 conversions.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
#include "shared_early_ub.hpp"

#define __gm__
#define __ubuf__
#define __aicore__
#define __simd_vf__
using bfloat16_t = uint16_t;
constexpr uint32_t g_coreType = 1, AIC = 0, EVENT_ID0 = 0, EVENT_ID1 = 1, PIPE_ALL = 0;
constexpr uint32_t H = 3584, Rows = 64, INT_CACHELINE = 16;
namespace Catlass::Arch { struct Ascend950 { static constexpr uint32_t UB_SIZE = TEST_UB_SIZE; }; }
namespace AscendC { enum class CacheMode { CACHE_MODE_DISABLE }; }
namespace MegaMoeSharedBF16 { constexpr int toBF = 1, toFloat = 2; }

static bfloat16_t bf(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}
static float fp(bfloat16_t b)
{
    uint32_t bits = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
namespace Reg {
enum class LoadDist { DIST_UNPACK_B16 };
enum class StoreDist { DIST_PACK_B32 };
enum class MaskPattern { ALL };
template<class T> using RegTensor = std::array<T, 64>;
template<class, MaskPattern> constexpr int CreateMask() { return 64; }
template<class T, LoadDist>
void DataCopy(RegTensor<T>& dst, const T* src) { std::copy_n(src, 64, dst.data()); }
template<class T, StoreDist>
void DataCopy(T* dst, const RegTensor<T>& src, int n) { std::copy_n(src.data(), n, dst); }
template<class T, class U, int Mode>
void Cast(RegTensor<T>& dst, const RegTensor<U>& src, int n)
{
    for (int i = 0; i < n; ++i) {
        if constexpr (Mode == MegaMoeSharedBF16::toBF) dst[i] = bf(src[i]);
        else dst[i] = fp(src[i]);
    }
}
void Add(RegTensor<float>& out, const RegTensor<float>& a, const RegTensor<float>& b, int n)
{
    for (int i = 0; i < n; ++i) out[i] = a[i] + b[i];
}
}  // namespace Reg

enum class TPosition { VECIN, VECOUT };
enum class HardEvent { V_MTE2, MTE2_V, MTE3_V, V_MTE3, MTE3_S };
enum class MemDsbT { ALL };
static bool credits[5][2];
static uint32_t reads, stores, waits, barriers, probes, expectedPrefix, first, highWater;
static int32_t counters[16 * INT_CACHELINE];
static int32_t* expectedFlag;
static bool writePending;
template<HardEvent Kind> void SetFlag(unsigned int slot)
{
    assert(slot < 2 && !credits[int(Kind)][slot]);
    credits[int(Kind)][slot] = true;
}
template<HardEvent Kind> void WaitFlag(unsigned int slot)
{
    assert(slot < 2 && credits[int(Kind)][slot]);
    credits[int(Kind)][slot] = false;
    if constexpr (Kind == HardEvent::MTE3_S) {
        assert(writePending);
        writePending = false;
    }
}
template<int> void PipeBarrier() {}
template<MemDsbT> void DataSyncBarrier() { ++barriers; }
int32_t ReadGmByPassDCache(int32_t* flag)
{
    assert(flag == expectedFlag);
    ++probes;
    return *flag;
}
void WaitUntilGmFlagAtLeast(int32_t* flag, int target)
{
    assert(flag == expectedFlag && target == 14);
    if (!waits) {
        assert(reads == expectedPrefix && !stores && barriers == (expectedPrefix != 0));
        *flag = target;
    }
    ++waits;
}
static std::vector<bfloat16_t> route(Rows * 8 * H), shared(Rows * H), output(Rows * H), reference(Rows * H);
static std::array<bfloat16_t, TEST_UB_SIZE / 2> ub;
template<class T> struct GlobalTensor {
    T* ptr = nullptr;
    uint64_t offset = 0;
    void SetL2CacheHint(AscendC::CacheMode) {}
    void SetGlobalBuffer(T* p) { ptr = p; }
    GlobalTensor operator[](uint64_t index) const { return {ptr, offset + index}; }
};
template<class T> struct LocalTensor {
    TPosition pos;
    uint32_t addr, count;
    LocalTensor(TPosition p, uint32_t a, uint32_t n) : pos(p), addr(a), count(n)
    {
        assert(!(a % 32U) && a + n * sizeof(T) <= TEST_UB_SIZE);
        highWater = std::max(highWater, a + n * uint32_t(sizeof(T)));
    }
    LocalTensor operator[](uint32_t i) const
    {
        assert(i < count);
        return {pos, addr + i * uint32_t(sizeof(T)), count - i};
    }
    T* GetPhyAddr() const { return ub.data() + addr / sizeof(T); }
};
struct DataCopyExtParams { uint32_t count, bytes, stride, dstStride, reserved; };
template<class T> struct DataCopyPadExtParams { bool pad; uint32_t a, b, c; };
template<class T> void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n)
{
    assert(!writePending && n <= dst.count && dst.pos == TPosition::VECIN && barriers);
    if (src.ptr == route.data()) {
        assert(src.offset == uint64_t(first + reads) * 8 * H && n == 8 * H);
        assert(reads < Rows);
        std::copy_n(src.ptr + reads * n, n, dst.GetPhyAddr());
        ++reads;
    } else {
        assert(src.ptr == shared.data() && waits && *expectedFlag == 14);
        assert(barriers == 1 + (expectedPrefix != 0));
        assert(src.offset >= uint64_t(first) * H && src.offset + n <= uint64_t(first + Rows) * H);
        std::copy_n(src.ptr + (src.offset - uint64_t(first) * H), n, dst.GetPhyAddr());
    }
}
template<class T> void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyExtParams p,
                                   DataCopyPadExtParams<T> pad)
{
    assert(p.count == 8 && p.bytes == H * 2 && !p.stride && !p.dstStride && !pad.pad);
    DataCopy(dst, src, p.count * p.bytes / sizeof(T));
}
template<class T> void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t n)
{
    assert(dst.ptr == output.data() && dst.offset == uint64_t(first + stores) * H);
    assert(waits && n <= src.count && src.pos == TPosition::VECOUT && !writePending);
    if (!stores && expectedPrefix) {
        assert(n == expectedPrefix * H);
        writePending = true;
    } else assert(n == H);
    assert(stores + n / H <= Rows);
    std::copy_n(src.GetPhyAddr(), n, dst.ptr + stores * H);
    stores += n / H;
}
struct Job { uint32_t jobIndex, totalJobs; };
struct TokenUnpermuteConfig { Job job; uint32_t sharedDownRows; int32_t* sharedDownReady; bfloat16_t* sharedOutput; };
struct MoeStageCommonConfig { uint32_t tokenNum; };
struct Params { struct { bfloat16_t* combineSendPtr; } peermemInfo; bfloat16_t* y2GmAddr; };
struct Range { uint32_t start, count; };
Range TilingByJobContext(uint32_t, uint32_t, uint32_t, uint32_t) { return {}; }
#include "shared_early_device.hpp"

static void trial(uint32_t worker, int32_t ready, bool enable)
{
    first = worker * Rows;
    std::fill(ub.begin(), ub.end(), 0x7fc1);
    std::fill(output.begin(), output.end(), 0x7fc1);
    std::fill_n(counters, 16 * INT_CACHELINE, -1);
    expectedFlag = counters + worker / 4U * INT_CACHELINE;
    *expectedFlag = ready;
    reads = stores = waits = barriers = probes = highWater = 0;
    expectedPrefix = enable && TEST_UB_SIZE >= 229376U && ready <= 10 ? 16 : 0;
    TokenUnpermuteConfig config{{worker, 64}, 256, counters, shared.data()};
    Params params{{route.data()}, output.data()};
    MegaMoeImpl::UnpermuteFinalPacked(config, {4096}, params, worker, enable);
    assert(reads == Rows && stores == Rows && output == reference && !writePending);
    assert(probes == (enable && TEST_UB_SIZE >= 229376U));
    assert(highWater == (expectedPrefix ? 229376U : 143360U));
    for (auto& event : credits) for (bool bit : event) assert(!bit);
}
int main()
{
    uint32_t seed = 427;
    auto input = [&]() {
        seed = seed * 1664525U + 1013904223U;
        return bfloat16_t(((seed >> 16) & 0x807fU) | ((115 + seed % 24) << 7));
    };
    for (auto& v : route) v = input();
    for (auto& v : shared) v = input();
    unsigned rounded = 0;
    for (uint32_t i = 0; i < Rows * H; ++i) {
        uint32_t at = i / H * 8 * H + i % H;
        float sum = fp(route[at]);
        for (uint32_t k = 1; k < 8; ++k) sum += fp(route[at + k * H]);
        reference[i] = bf(fp(bf(sum)) + fp(shared[i]));
        rounded += reference[i] != bf(sum + fp(shared[i]));
    }
    assert(rounded > 1000);
    for (uint32_t worker = 0; worker < 64; ++worker) {
        trial(worker, int(worker % 15U), true);
        trial(worker, int(worker % 15U), false);
    }
}
