#!/usr/bin/env bash
# Build only the W8A8 training device library. Requires a configured CANN environment.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
build_dir=${BUILD_DIR:-"$root/build/w8a8-device-fast"}
python=${PYTHON:-python3}
: "${ASCEND_HOME_PATH:?Source the CANN set_env.sh first}"
: "${SHMEM_ROOT:?Set SHMEM_ROOT to the installed SHMEM SDK}"
export LD_LIBRARY_PATH="$SHMEM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S "$root" -B "$build_dir" \
    -DPython_EXECUTABLE="$(command -v "$python")" \
    -Dpybind11_DIR="$("$python" -m pybind11 --cmakedir)" \
    -DASCEND_HOME_PATH="$ASCEND_HOME_PATH" -DSHMEM_ROOT="$SHMEM_ROOT" \
    -DCATLASS_ROOT="${CATLASS_ROOT:-$root/third-party/catlass}" \
    -DDEEPEP_BUILD_MEGAMOE=ON -DDEEPEP_MEGAMOE_BUILD_MODE=w8a8_train \
    -DDEEPEP_MEGAMOE_UDMA=ON -DDEEPEP_MEGAMOE_TIMER=OFF \
    -DDEEPEP_MEGAMOE_TIMER_DETAIL=OFF -DDEEPEP_MEGAMOE_FAST_COMPILE=ON
cmake --build "$build_dir" --target megamoe_device --parallel "${W8A8_JOBS:-9}"
