"""Run from the DeepEP root with python -B -m unittest experiments.megamoe.tests.commbench.test_commbench."""

import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from .plan import Case, Program, STAGES
from .evidence import measured
from .routes import EPS, MODELS, Routes, Shape, cut, peer_order
from .verify import aggregate, check_plan, chunks

HERE = Path(__file__).resolve().parent


class Replay(unittest.TestCase):
    def test_all_shapes(self):
        for model, (_, _, k, total) in MODELS.items():
            for ep in EPS:
                s = Shape(model, ep)
                self.assertEqual(s.experts * ep, total)
                self.assertEqual(sorted(peer_order(ep - 1, ep)), list(range(ep)))
                p = Program(Case(s, STAGES), ep - 1, Routes(s))
                check_plan(p)
                rows = k * 4096 * (ep - 8) // ep
                for stage, record in p.summary()["stages"].items():
                    self.assertEqual(record["rows"], rows)
                    self.assertEqual(record["six_bytes"] + record["two_bytes"], rows * sum(s.widths(stage)))
                    self.assertEqual(record["wqe"], rows * (2 if stage in ("dy", "x") else 1))
                self.assertEqual(sorted(p.qps), list(range(32)))

    def test_reference_dispatch(self):
        s = Shape("p2small", 32)
        r = Routes(s)
        for groups, turn, win, expected in [
            (6, 24, 24, 1195),
            (6, 24, 48, 1171),
            (6, 48, 24, 1152),
            (6, 48, 48, 690),
            (8, 64, 64, 384),
            (12, 96, 96, 427),
        ]:
            p = Program(Case(s, groups=groups, turn=turn, window=win), 0, r)
            info = p.summary()["stages"]["dispatch"]
            self.assertEqual(info["quiet"], expected)
            self.assertEqual(info["bytes"], 92012544)
            self.assertEqual(sum(n * count for n, count in info["window_histogram"].items()), 24576)

    def test_route_conservation(self):
        self.assertEqual(cut([0, 2, 4, 7], 8), [0, 2, 3, 3])
        s = Shape("p2small", 16)
        for mode in ("random", "fixed", "expert_hot", "rank_hot", "node_hot"):
            r = Routes(s, mode, seed=71)
            for rank in (0, 15):
                expected = np.flatnonzero((r.ids // s.experts).ravel() == rank)
                for groups in (4, 6, 12):
                    ids, waves = r.layout(rank, groups)
                    np.testing.assert_array_equal(np.sort(ids), expected)
                    self.assertEqual(sum(t[2] for w in waves for t in w), expected.size)
            check_plan(Program(Case(s, ("dispatch", "combine")), 0, r))

    def test_exact_routes_empty_and_overload(self):
        s = Shape("p1", 16)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "topk.npy"
            ids = np.broadcast_to(np.arange(6), (16, 4096, 6))
            np.save(path, ids)
            routes = Routes(s, "trace", path=path)
            p = Program(Case(s), 1, routes)
            self.assertEqual(p.summary()["payload_bytes"], 0)
            check_plan(p)
            np.save(path, ids * 0)
            with self.assertRaises(ValueError):
                Routes(s, "trace", path=path)

    def test_timer(self):
        s = Shape("p2small", 32)
        r = Routes(s)
        c = Case(s, ("combine",))
        t = {
            "0": {
                "meta": {"world_size": 32, "shape": dict(M=4096, H=3584, F=1792, topk=8, experts_per_rank=8)},
                "waves": [
                    dict(wave=i, groups=n, rows=n * 256, combine_start=300 + i * 10)
                    for i, n in enumerate([6] * 21 + [2])
                ],
            }
        }
        p = Program(c, 0, r, t)
        self.assertEqual(min(o.ns for lane in p.lanes for o in lane if o.count), 300000)
        t["0"]["waves"][0]["rows"] -= 1
        with self.assertRaises(ValueError):
            Program(c, 0, r, t)

    def test_edge_budgets(self):
        s = Shape("p2small", 32, 8192)
        r = Routes(s)
        p = Program(Case(s, ("dispatch", "combine"), groups=8, head=4, tail=4), 17, r)
        check_plan(p)
        for ch in p.channels:
            self.assertEqual(ch.groups, [4] + [8] * 31 + [4])
            self.assertEqual(len(ch.indices), 65536)

    def test_invalid(self):
        for opts in (
            dict(window=0),
            dict(submit=33),
            dict(raw_bytes=16),
            dict(turn=300),
            dict(stages=("dy",), submit=3),
            dict(raw_bytes=1024, hop=2),
        ):
            with self.assertRaises(ValueError):
                Case(Shape("p1", 16), **opts)

    def test_payload_oracle(self):
        c = Case(Shape("p1", 16), ("dispatch", "combine"), raw_bytes=64, rows=96, pack=4)

        def get(rank, nonce):
            return {(src, sym): b for src, sym, _, b in chunks(Program(c, rank), nonce)}

        a, b = get(0, 1), get(8, 1)
        for put in (True, False):
            np.testing.assert_array_equal(a[True, not put], b[False, put])
            self.assertFalse(np.array_equal(a[True, not put], get(8, 2)[False, put]))

    def test_aggregate(self):
        data = [dict(rank=r, verified=True, qp_routes=256, payload_bytes=150000, us=[10, 10, 10]) for r in range(16)]
        data[5]["us"][0] = 15
        data[8]["us"][1] = 20
        result = aggregate(data, 16)
        self.assertEqual((result["p50_us"], result["p95_us"], result["effective_GBps_per_rank"]), (15, 20, 10))
        doc = dict(
            schema="commbench/1",
            status="device_verified",
            loops=3,
            route_sha256=None,
            traffic="synthetic",
            release="unpaced",
            configs=[dict(shape=dict(ep=16))],
            results=[dict(ranks=data, aggregate=result)],
        )
        self.assertEqual(list(measured(doc))[0]["rank_max_us"], [15, 20, 10])
        with self.assertRaises(ValueError):
            list(measured(dict(doc, status="cpu_plan")))
        with self.assertRaises(ValueError):
            list(measured(dict(doc, loops=4)))
        with self.assertRaises(ValueError):
            aggregate(data[:-1], 16)


def compile_mock(directory):
    home = Path(directory)
    for name in ("probe.cpp", "host_mock.cpp"):
        shutil.copyfile(HERE / name, home / name)
    if shutil.which("g++") or shutil.which("clang++"):
        cmd = [shutil.which("g++") or "clang++", "-O2", "-std=c++17", "host_mock.cpp", "-o", "test.exe"]
    elif os.name == "nt":
        scripts = sorted(
            Path(os.environ["ProgramFiles"]).glob("Microsoft Visual Studio/*/*/VC/Auxiliary/Build/vcvars64.bat")
        )
        if not scripts and not shutil.which("cl"):
            raise unittest.SkipTest("no host C++17 compiler")
        init = "" if shutil.which("cl") else f'call "{scripts[-1]}" >nul || exit /b 1\n'
        (home / "test.cmd").write_text(init + "cl /nologo /EHsc /std:c++17 /utf-8 /O2 host_mock.cpp /Fe:test.exe\n")
        cmd = ["cmd.exe", "/d", "/c", "test.cmd"]
    else:
        raise unittest.SkipTest("no host C++17 compiler")
    subprocess.run(cmd, cwd=directory, check=True, env=dict(os.environ, TMP=directory, TEMP=directory), timeout=90)
    return home / "test.exe"


def signature(p):
    # Independent reconstruction from channel semantics (no encoded ABI fields).
    bases, loc, sym = [], 0, 0
    for c in p.channels:
        bases.append((loc, sym))
        loc += c.local_rows * (c.width + c.scale)
        sym += c.sym_rows * (c.width + c.scale)
    digest = 0
    for owner, lane in enumerate(p.lanes):
        for op in lane:
            c = p.channels[op.channel]
            for i in range(op.first, op.first + op.count):
                local_base, remote_base = bases[op.channel]
                for width in (c.width, c.scale):
                    if not width:
                        continue
                    x = local_base + i * width
                    y = remote_base + int(c.indices[i]) * width
                    digest = (digest * 131 + x + 3 * y + 7 * op.peer + 11 * p.qps[owner] + 13 * width + c.put) % 2**64
                    local_base += width * c.local_rows
                    remote_base += width * c.sym_rows
    return digest


class DeviceLoop(unittest.TestCase):
    def test_recorded_wqes(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = compile_mock(tmp)
            for ep, stages, opts in [
                (16, ("dispatch", "combine"), dict(raw_bytes=4096, pack=4, plane="two")),
                (32, ("combine",), dict(gap_us=3.5)),
                (64, ("dispatch",), dict(window=48, turn=24, submit=12)),
                (128, ("dy", "x", "dx"), {}),
            ]:
                s = Shape("p2small" if ep < 64 else "p1", ep, 8192 if ep == 128 else 4096)
                c = Case(s, stages, **opts)
                p = Program(c, ep - 1, None if c.raw_bytes else Routes(s, "random" if ep == 128 else "balanced"))
                check_plan(p)
                bounds, ops, ids, loc, sym = p.encode()
                header = struct.pack("<6I", ep, p.rank, loc, sym, ops.size, ids.size)
                blob = header + bounds.tobytes() + ops.tobytes() + ids.tobytes()
                got = subprocess.check_output([str(binary)], input=blob, timeout=30)
                stats = p.summary()["stages"].values()
                expected = [sum(a[k] for a in stats) for k in ("bytes", "wqe", "submits", "quiet")]
                self.assertEqual(list(map(int, got.split())), expected + [signature(p)])


if __name__ == "__main__":
    unittest.main()
