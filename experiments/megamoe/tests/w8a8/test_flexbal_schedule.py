"""Host-only coverage tests. FLEXBAL_TEST_META adds actual frozen placement matrices."""
import importlib.util
import os
from pathlib import Path
import random
import shutil
import subprocess

import numpy as np
import pytest


HERE = Path(__file__).resolve().parent


def helpers(file):
    spec = importlib.util.spec_from_file_location(file, HERE / (file + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("fixture", [
    "flex_backward_pipeline", "early_guest_dx", "cube_schedule", "dz_done_readiness", "vector_pipeline",
    "dx_teams", "owner_sum", "dy_pipe", "hp_pipe",
])
def test_backward_device_cursors(tmp_path, fixture):
    _run_device_fixture(tmp_path, fixture)


@pytest.mark.parametrize("detail", [False, True])
def test_forward_fix_carry(tmp_path, detail):
    _run_device_fixture(tmp_path, "fix_carry", detail)


def test_forward_peer_cut(tmp_path):
    _run_device_fixture(tmp_path, "peer_cut")


def test_forward_replica_window(tmp_path):
    _run_device_fixture(tmp_path, "replica_window")


def test_forward_dispatch_meta_batch(tmp_path):
    _run_device_fixture(tmp_path, "dispatch_meta_batch")


def _run_device_fixture(tmp_path, fixture, detail=False):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("Need a C++17 compiler")
    exe = tmp_path / ("pipeline.exe" if os.name == "nt" else "pipeline")
    command = [compiler] if compiler else [zig, "c++"]
    extra = ["-DDEEPEP_MEGAMOE_TIMER_DETAIL"] if detail else []
    # Zig's optimized host build defines NDEBUG. Keep these cursor
    # comparisons and the delayed weight-publisher checks active.
    if fixture in ("peer_cut", "replica_window"):
        extra.append("-UNDEBUG")
    if fixture == "peer_cut":
        extra.extend(["-iquote", str(HERE.parents[3])])
    if fixture in ("dx_teams", "owner_sum"):
        headers = ("shmem.h",) if fixture == "dx_teams" else ("mc2_common/mc2_kernel_utils.hpp",
                                                              "timer/ascend_timer_device.hpp")
        for name in ("kernel_operator.h", *headers):
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).touch()
        extra = ["-I" + str(tmp_path)]
    # Zig c++ -O2 sets NDEBUG. The host fixtures check device invariants with assert.
    subprocess.run([*command, "-std=c++17", "-O2", "-UNDEBUG", *extra, "-I" + str(HERE.parents[1] / "csrc"),
                    str(HERE / f"{fixture}_test.cpp"), "-o", str(exe)], check=True, timeout=120)
    subprocess.run([str(exe)], check=True, timeout=45)


def test_physical_wave_coverage():
    """Replay row-group ownership independent of hardware timings, including partial groups."""
    fwd = helpers("test_forward_pipeline")
    placement = helpers("test_owner_cost")
    rng = random.Random(1214)
    for name, initial in placement.cases():
        plans = [initial]
        alternative = placement.oc.owner_cost(initial)
        if not np.array_equal(initial, alternative):
            plans.append(alternative)
        for a in plans:
            for rank in range(32):
                home = a[rank * 8:rank * 8 + 8, rank]
                guests = a[np.arange(256)//8 != rank, rank]
                counts = np.r_[home, guests[guests > 0]]
                assert len(counts) <= 16
                groups = fwd.groups(counts)
                # A split final GMM1 wave and the six-group Dispatch cursor
                # must name identical rows even with holes in the home slots.
                produced, returned = [], []
                while len(produced) < len(groups):
                    index = len(produced)
                    width = 3 if len(groups) - index <= 6 else 6
                    produced.extend(groups[index:index + width])
                pending = 0
                for wave, first in enumerate(range(0, len(groups), 6)):
                    rows = groups[first:first + 6]
                    order, mask = fwd.turns(len(rows), [rng.randrange(5) for _ in rows], 2 + wave % 2)
                    assert not mask
                    for i, _ in order:
                        returned.append(rows[i])
                        # Rotated ownership sends at most ceil(valid / 32)
                        # rows per worker. Include one in-flight GET window.
                        pending += (rows[i][2] + 31) // 32
                        assert pending <= 192 and pending + 24 <= 216
                    if (wave + 1) % 4 == 0 or first + len(rows) == len(groups):
                        pending = 0
                assert pending == 0 and sorted(returned) == produced == groups, (name, rank)
                assert sum(n for _, _, n in returned) == int(a[:, rank].sum())
                # dP cannot borrow a page across a nonaligned home/guest split.
                split, total = int(sum(home)), int(sum(counts))
                first_guest = (split + 1023) // 1024 * 1024
                pages = list(range(first_guest, total - 1023, 1024)) + list(range(0, split - 1023, 1024))
                pages = pages[:rng.randrange(len(pages) + 1)]
                done = np.zeros(total, dtype=np.uint8)
                for page in pages:
                    assert page >= split or page + 1024 <= split
                    done[page:page+1024] += 1
                for start in range(0, total, 1024):
                    if start not in pages:
                        done[start:start+1024] += 1
                assert np.all(done == 1), (name, rank, split, total)
