#!/usr/bin/env bash
# Source the CANN environment first, then pass the SDK matching the training wheel.
set -euo pipefail
sdk=${ASCEND_HOME_PATH:?source CANN set_env.sh first}
shmem=${1:?usage: bash build.sh SHMEM_SDK NEW_BUILD_DIRECTORY}
out=${2:?missing new build directory}
src="$(cd "$(dirname "$0")" && pwd)/probe.cpp"
compiler="$sdk/tools/bisheng_compiler/bin/bisheng"
test -x "$compiler"
test -f "$shmem/lib/libshmem.so"
test -f "$shmem/deepep-sdk.json"
mkdir -- "$out"
includes=(-I"$shmem/include" -I"$shmem/src" -I"$shmem/src/device" -I"$shmem/src/device_simt"
          -I"$sdk/include" -I"$sdk/pkg_inc" -I"$sdk/pkg_inc/runtime"
          -I"$sdk/include/experiment/runtime" -I"$sdk/aarch64-linux/asc/include"
          -I"$sdk/compiler/tikcpp/tikcfw" -I"$sdk/compiler/tikcpp/tikcfw/interface"
          -I"$sdk/compiler/tikcpp/tikcfw/impl")
"$compiler" -O2 -std=c++17 -fPIC -xasc --npu-arch=dav-3510 --cce-auto-infer-kernel-type=false \
  --cce-auto-sync=off "${includes[@]}" -c "$src" -o "$out/probe.o"
"$compiler" -shared --cce-fatobj-link "$out/probe.o" -L"$shmem/lib" -L"$sdk/lib64" \
  -lshmem -lruntime -lascendcl -o "$out/libcommbench.so"
sha256sum "$src" "$shmem/deepep-sdk.json" "$shmem/lib/libshmem.so" "$out/libcommbench.so" > "$out/SHA256SUMS"
cat "$out/SHA256SUMS"
