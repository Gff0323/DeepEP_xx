"""Compile the actual shared launch against CPU LibTorch, without the NPU runtime."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_shared_backward_workspace(tmp_path):
    torch = pytest.importorskip("torch")
    source = Path(__file__).with_name("shared_backward_workspace_test.cpp")
    csrc = source.parents[1] / "csrc"
    # Shadow only the NPU host utilities. The test supplies CPU checks and no-op stream recording.
    shutil.copy(csrc / "shared_bf16.hpp", tmp_path)
    (tmp_path / "host_utils.hpp").touch()
    root = Path(torch.__file__).parent
    lib = root / "lib"
    includes = [tmp_path, csrc, root / "include", root / "include/torch/csrc/api/include"]
    env = os.environ.copy()
    if os.name == "nt":
        scripts = sorted(
            Path(os.environ["ProgramFiles"]).glob("Microsoft Visual Studio/*/*/VC/Auxiliary/Build/vcvars64.bat")
        )
        if not scripts and not shutil.which("cl"):
            pytest.skip("MSVC is required for Windows LibTorch")
        init = "" if shutil.which("cl") else f'call "{scripts[-1]}" >nul || exit /b 1\n'
        flags = " ".join(f'/I"{i}"' for i in includes)
        (tmp_path / "build.cmd").write_text(
            init + f'cl /nologo /std:c++17 /utf-8 /MD /EHsc /bigobj {flags} "{source}" '
            f'/Fe:check.exe /link /LIBPATH:"{lib}" torch.lib torch_cpu.lib c10.lib\n'
        )
        cmd = ["cmd.exe", "/d", "/c", "build.cmd"]
        env["PATH"] = str(lib) + os.pathsep + env["PATH"]
        binary = tmp_path / "check.exe"
    else:
        compiler = os.getenv("CXX") or shutil.which("c++") or shutil.which("clang++")
        if not compiler:
            pytest.skip("C++ compiler required")
        binary = tmp_path / "check"
        cmd = [
            compiler,
            "-std=c++17",
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
            *(f"-I{i}" for i in includes),
            str(source),
            f"-L{lib}",
            f"-Wl,-rpath,{lib}",
            "-ltorch",
            "-ltorch_cpu",
            "-lc10",
            "-o",
            str(binary),
        ]
    subprocess.run(cmd, cwd=tmp_path, env=env, check=True, timeout=180)
    subprocess.run([str(binary)], cwd=tmp_path, env=env, check=True, timeout=30)
