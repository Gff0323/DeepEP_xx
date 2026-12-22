"""CPU-only checks of the MegaMoE device dependency and object cache contract."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from experiments.megamoe.scripts import compile_device as device


@pytest.mark.skipif(not shutil.which("cmake"), reason="requires CMake")
@pytest.mark.parametrize("policy", ["default", "fast"])
def test_w8a8_variants(tmp_path, policy):
    """Exercise the real CMake target graph without CANN or a device compiler."""
    module = Path(__file__).resolve().parents[1] / "cmake" / "W8A8Variants.cmake"
    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.20)
project(variants NONE)
set(BISHENG "${CMAKE_COMMAND}")
set(megamoe_device_flags -E echo)
function(megamoe_device_object object source)
    add_custom_command(OUTPUT "${object}" COMMAND "${CMAKE_COMMAND}" -E touch "${object}")
    file(WRITE "${object}.flags" "${ARGN}")
endfunction()
include("${VARIANT_MODULE}")
file(WRITE "${CMAKE_BINARY_DIR}/objects" "${megamoe_objects}")
"""
    )
    build = tmp_path / "build"
    subprocess.run(["cmake", "-S", tmp_path, "-B", build, f"-DVARIANT_MODULE={module.as_posix()}",
                    f"-DDEEPEP_MEGAMOE_COMPILE_POLICY={policy}"], check=True)
    subprocess.run(["cmake", "--build", build, "--target", "megamoe_objects_w8a8"], check=True)
    names = ["forward"] if policy == "default" else ["forward", "forward_shared"]
    variants = {"backward": ("false", "false"), "backward_flexbal": ("false", "true"),
                "backward_recompute": ("true", "false"), "backward_recompute_flexbal": ("true", "true")}
    expected = [build / f"mega_moe_w8a8_{name}.o" for name in [*names, *variants]]
    assert [Path(s) for s in (build / "objects").read_text().split(";")] == expected
    for obj in expected:
        assert obj.is_file()
        flags = obj.with_suffix(".o.flags").read_text().split(";")
        assert "-fno-inline-functions" not in flags
        assert ("-DDEEPEP_W8A8_STAGE_NOINLINE=1" in flags) == (policy == "fast")
        name = obj.stem.removeprefix("mega_moe_w8a8_")
        split = policy == "fast" and name in names
        assert ("-DDEEPEP_W8A8_FWD_NOINLINE=1" in flags) == split
        shared_flags = [flag for flag in flags if flag.startswith("-DDEEPEP_W8A8_FWD_SHARED=")]
        assert shared_flags == ([f"-DDEEPEP_W8A8_FWD_SHARED={int(name == 'forward_shared')}"] if split else [])
        if name in variants:
            recompute, flexbal = variants[name]
            assert f"-DDEEPEP_W8A8_BWD_KERNEL={obj.stem}" in flags
            assert f"-DDEEPEP_W8A8_BWD_ENTRY={obj.stem}_do" in flags
            assert f"-DDEEPEP_W8A8_BWD_RECOMPUTE={recompute}" in flags
            assert f"-DDEEPEP_W8A8_BWD_FLEXBAL={flexbal}" in flags


@pytest.fixture
def entries(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEEPEP_MEGAMOE_OBJECT_CACHE", raising=False)
    for name in ("bisheng", "f.cpp", "b.cpp", "shared.h", "host.hpp", "cube.h", "private b.h"):
        Path(name).write_bytes(name.encode())
    builds = []

    def invoke(cmd, check):
        assert check
        if "-M" in cmd:
            files = ["shared.h"]
            if "--cce-host-only" in cmd:
                files += ["host.hpp"]
            elif "-D__DAV_C310_CUBE__=1" in cmd:
                files += ["cube.h"]
            elif cmd[-1] == "b.cpp":
                files += ["private\\ b.h"]
            Path(cmd[cmd.index("-MF") + 1]).write_text("entry: " + " \\\n ".join(files) + "\n")
        else:
            assert cmd[-4] == "-c"
            builds.append(cmd)
            Path(cmd[-1]).write_bytes(b"binary")

    monkeypatch.setattr(device.subprocess, "run", invoke)
    return builds


def test_device_passes_and_unchanged_compiler_command(entries):
    for name in ("f", "b"):
        command = ["bisheng", "-O2", "-xasc"]
        device.compile_entry(name + ".o", name + ".cpp", command)
        assert entries[-1] == command + ["-c", name + ".cpp", "-o", name + ".o"]
        text = Path(name + ".o.d").read_text()
        assert text.startswith(name + ".o:")
        assert all(path in text for path in ("host.hpp", "shared.h", "cube.h", name + ".cpp"))
        assert ("private\\ b.h" in text) == (name == "b")


@pytest.mark.skipif(os.name != "posix", reason="Linux object-cache directory permissions")
def test_device_cache_invalidation(entries, tmp_path, monkeypatch):
    root = tmp_path / "objects"
    monkeypatch.setenv("DEEPEP_MEGAMOE_OBJECT_CACHE", str(root))

    def build(name="b", flags=()):
        device.compile_entry(name + ".o", name + ".cpp", ["bisheng", *flags])

    build()
    saved, = root.iterdir()
    for file in ("b.o", "b.o.d"):
        Path(file).unlink()
    build()
    assert len(entries) == 1 and Path("b.o").read_bytes() == b"binary"
    assert "cube.h" in Path("b.o.d").read_text()
    saved.write_bytes(hashlib.sha256(b"binary").digest() + b"broken")
    build()
    assert len(entries) == 2
    build("f")
    for header in ("private b.h", "shared.h", "cube.h", "host.hpp", "bisheng"):
        before = len(entries)
        path = Path(header)
        stat = path.stat()
        path.write_bytes(b"modified")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        build()
        build("f")
        assert len(entries) - before == (1 if header == "private b.h" else 2)
    before = len(entries)
    build(flags=["-DTIMER=1"])
    build(flags=["-DTIMER=1"])
    assert len(entries) == before + 1


def test_no_publication_on_scan_failure(entries, monkeypatch):
    def fail(*args, **kw):
        raise subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(device.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        device.compile_entry("b.o", "b.cpp", ["bisheng"])
    assert not Path("b.o.d").exists() and not Path("b.o").exists()
