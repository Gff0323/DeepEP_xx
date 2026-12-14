"""Check all EP32 device search starts against an independent NumPy implementation."""
from pathlib import Path
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("owner_cost", ROOT / "scripts/p50/owner_cost.py")
oc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(oc)

# Build the actual device algorithm as ordinary C++17, substituting only UB reads.
HARNESS = r"""
#include "moonep_owner_cost.hpp"
#include <cstdio>
struct Matrix {
    int a[8192];
    int GetValue(int i) {return a[i];}
};
int main() {
    using namespace MegaMoeBalance::OwnerCost;
    Matrix a;
    while (std::scanf("%d", &a.a[0]) == 1) {
        for(int i=1;i<8192;i++) if (std::scanf("%d", &a.a[i])!=1) return 2;
        for (int seed=0;seed<32;seed++) {
            Candidate c;
            auto key=Trial(a,seed,78080,c);
            std::printf("%lld",static_cast<long long>(key));
            if (key!=INT64_MAX)
                for(int i=0;i<c.count;i++) std::printf(" %d %d %d",c.expert[i],c.receiver[i],c.rows[i]);
            std::printf("\n");
        }
    }
}
"""


def cases():
    ids = np.arange(256)
    balanced = np.zeros((256, 32), dtype=np.int64)
    balanced[ids, ids // 8] = 4096
    yield "balanced", balanced
    split = balanced.copy()
    split[0, 0] = 0
    split[1, 0] += 4096
    for d, rows in enumerate((1, 255, 257, 1023, 1537, 49), 1):
        split[1, d] += rows
        split[1, 0] -= rows
        split[d*8, d] -= rows
        split[d*8, 0] += rows
    yield "empty-multi-tail", split
    hot = balanced.copy()
    for rank in range(1, 17):
        n = 2396
        hot[rank*8, rank] -= n
        hot[rank%8, rank] += n
    yield "single-2.17x", hot
    for rng_seed in range(6):
        a = balanced.copy()
        rng = np.random.default_rng(rng_seed)
        for rank in range(16):
            target = int(rng.integers(16, 32))
            e = rank * 8 + int(rng.integers(0, 8))
            rows = int(rng.integers(128, 3850))
            a[e, rank] -= rows
            a[target*8 + rank%8, rank] += rows
        yield "random-" + str(rng_seed), a
    for name in os.environ.get("FLEXBAL_TEST_META", "").split(os.pathsep):
        if name:
            with np.load(name, allow_pickle=False) as meta:
                yield Path(name).stem, meta["allocation_cpu"].astype(np.int64).reshape(256, 32)


def test_owner_cost():
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        import pytest
        pytest.skip("Need a C++17 compiler")
    tests = list(cases())
    with tempfile.TemporaryDirectory() as tmp:
        cpp = Path(tmp) / "owner.cpp"
        cpp.write_text(HARNESS, encoding="utf-8")
        exe = cpp.with_suffix(".exe" if os.name == "nt" else "")
        command = [compiler] if compiler else [zig, "c++"]
        subprocess.run([*command, "-std=c++17", "-O2", "-I" + str(ROOT / "csrc/kernels/mega_moe/common"),
                        str(cpp), "-o", str(exe)], check=True, timeout=120)
        payload = "\n".join(" ".join(map(str, a.T.ravel())) for _, a in tests)
        lines = iter(subprocess.check_output([str(exe)], input=payload, text=True, timeout=30).splitlines())
    for name, a in tests:
        counts = a.sum(1)
        base = oc.score(a)
        best = a
        best_score = base
        lo, hi = (int(np.min(a.sum(0))) - 32768, int(np.max(a.sum(0))) - 32768)
        for i in range(32):
            key, *flat = map(int, next(lines).split())
            ref = oc._trial(counts.tolist(), lo, hi, base[2], i)
            if ref is None or oc.score(ref) >= base:
                assert key == 2**63-1, (name, i, key)
                continue
            b = np.zeros_like(a)
            b[np.arange(256), np.arange(256)//8] = counts
            for e, d, n in np.array(flat).reshape(-1, 3):
                b[e, d] += n
                b[e, e//8] -= n
            np.testing.assert_array_equal(b, ref)
            assert np.all(b >= 0) and np.array_equal(counts, b.sum(1))
            assert np.max(b.sum(0)) <= hi+32768 and np.min(b.sum(0)) >= lo+32768
            assert ((b > 0) & (np.arange(256)[:, None]//8 != np.arange(32))).sum(0).max() <= 8
            peak, cross, copies, waste = obj = oc.score(b)
            assert key == (((peak * 8193 + cross) * 8193 + copies) << 22) + waste
            if obj < best_score:
                best, best_score = b, obj
        np.testing.assert_array_equal(best, oc.owner_cost(a))
        print(name, base, "=>", best_score, "max", best.sum(0).max())
    assert next(lines, None) is None


if __name__ == "__main__":
    test_owner_cost()
