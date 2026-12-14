// Record the same parameterized loop as the AIV kernel, without an SDK or NPU.
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#define BENCH_HOST_TEST
#define __global__
#define __vector__
#define __aicore__
#define __ubuf__
#define __gm__
using GM_ADDR = uintptr_t;  // offsets, never dereferenced except for command arrays
using U = uint32_t;
static U owner, live[32][128], batch;
static uint64_t bytes, wqes, bells, quiets, clock_ticks, signature = 0;
static U world, my_rank, local_size, sym_size;
static constexpr uintptr_t SYM = uintptr_t(1) << 36;
static constexpr uintptr_t LOCAL = uintptr_t(1) << 40;
U GetBlockIdx()
{
    return owner;
}
uint64_t GetSystemCycle()
{
    clock_ticks += 100;
    return clock_ticks;
}
enum { EVENT_ID0 };
enum class TPosition { VECCALC };
template <TPosition>
struct TBuf {
    uint8_t scratch[2048];
    template <class T>
    TBuf& Get()
    {
        return *this;
    }
    uint8_t* GetPhyAddr()
    {
        return scratch;
    }
};
struct TPipe {
    template <class B>
    void InitBuffer(B& b, U n)
    {
        assert(n == sizeof(b.scratch));
    }
};
struct aclshmemx_submit_state_t {
    U count = 0;
};
struct aclshmemx_defer_t {
    aclshmemx_submit_state_t& s;
    explicit aclshmemx_defer_t(aclshmemx_submit_state_t& v) : s(v) {}
};
struct aclshmemx_submit_t {
    aclshmemx_submit_state_t& s;
    explicit aclshmemx_submit_t(aclshmemx_submit_state_t& v) : s(v) {}
};
static void post(GM_ADDR local, GM_ADDR remote, U n, U p, U q, bool put)
{
    assert(local >= LOCAL && local + n <= LOCAL + local_size);
    assert(remote >= SYM && remote + n <= SYM + sym_size);
    assert(n && p < world && p / 8 != my_rank / 8);
    U expected = world == 16 ? owner : (owner & ~3u) | ((owner + 3u - my_rank % 4u) % 4u);
    assert(q == expected);
    ++live[owner][p];
    ++batch;
    ++wqes;
    bytes += n;
    signature = signature * 131 + (local - LOCAL) + 3 * (remote - SYM) + 7 * p + 11 * q + 13 * n + put;
}
static void submit(aclshmemx_defer_t m)
{
    assert(++m.s.count == batch && batch < 32);
}
static void submit(aclshmemx_submit_t m)
{
    assert(++m.s.count == batch && batch <= 32);
    batch = 0;
    ++bells;
}
template <class T, class M>
void aclshmemx_udma_qp_put_nbi(GM_ADDR r, GM_ADDR l, uint8_t*, U n, U p, U q, int, M mode)
{
    post(l, r, n, p, q, true);
    submit(mode);
}
template <class T, class M>
void aclshmemx_udma_qp_get_nbi(GM_ADDR l, GM_ADDR r, uint8_t*, U n, U p, U q, int, M mode)
{
    post(l, r, n, p, q, false);
    submit(mode);
}
void aclshmemx_udma_qp_quiet(U p, U q)
{
    assert(!batch && q < 32 && p < world);
    assert(q == (world == 16 ? owner : (owner & ~3u) | ((owner + 3u - my_rank % 4u) % 4u)));
    live[owner][p] = 0;
    ++quiets;
}
#include "probe.cpp"

static std::vector<U> read_words(U n)
{
    std::vector<U> v(n);
    if (n) std::cin.read(reinterpret_cast<char*>(v.data()), n * sizeof(U));
    assert(std::cin.good());
    return v;
}

int main()
{
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    auto h = read_words(6);
    world = h[0];
    my_rank = h[1];
    local_size = h[2];
    sym_size = h[3];
    auto bounds = read_words(33);
    auto ops = read_words(h[4]);
    auto ids = read_words(h[5]);
    assert(bounds.back() * kWords == ops.size());
    for (owner = 0; owner < 32; ++owner) {
        clock_ticks = 0;
        route_bench(SYM, LOCAL, GM_ADDR(bounds.data()), GM_ADDR(ops.data()), GM_ADDR(ids.data()), 1000);
        assert(!batch);
        for (U p = 0; p < world; ++p) assert(!live[owner][p]);
    }
    std::cout << bytes << ' ' << wqes << ' ' << bells << ' ' << quiets << ' ' << signature << '\n';
}
