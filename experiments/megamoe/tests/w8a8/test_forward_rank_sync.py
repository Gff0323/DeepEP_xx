"""Exercise the production forward rank handshake on CPU with bounded polling."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


HERE = Path(__file__).resolve().parent
DEVICE = HERE.parents[1] / "csrc/kernels/mega_moe"


@pytest.mark.parametrize("training", [False, True], ids=["inference", "w8a8-training"])
def test_forward_rank_sync(tmp_path, training):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("Need a C++17 compiler")
    command = [compiler] if compiler else [zig, "c++"]
    if training:
        command.append("-DDEEPEP_MEGAMOE_W8A8_TRAINING_FORWARD=1")

    source = (DEVICE / "common/mega_moe_utils.hpp").read_text(encoding="utf-8")
    wait = source.index("__aicore__ inline void GmSignalWaitBarrier(")
    start = source.index("__aicore__ inline void Bf16CrossRankSyncInWorldSize(")
    end = source.index("template <AscendC::HardEvent event, int32_t eventId>", start)
    (tmp_path / "rank_sync_device.hpp").write_text(
        source[wait:source.index("\n}", wait) + 2] + "\n" + source[start:end], encoding="utf-8"
    )
    exe = tmp_path / ("rank_sync.exe" if os.name == "nt" else "rank_sync")
    subprocess.run(
        [*command, "-std=c++17", "-O2", "-UNDEBUG", "-I" + str(tmp_path), "-I" + str(DEVICE),
         str(HERE / "forward_rank_sync_test.cpp"), "-o", str(exe)],
        check=True, timeout=120,
    )
    subprocess.run([str(exe)], check=True, timeout=15)
