#!/usr/bin/env bash
# One standalone 950DT binary per profile. No training wheel or SHMEM.
set -euo pipefail
out=${1:?usage: bash build.sh NEW_BUILD_DIRECTORY [flow|memup]}
profile=${2:-flow}
case "$profile" in
    flow) experts=6 ;;
    memup) experts=4 ;;
    *) echo "Expected flow or memup" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
m="$repo/experiments/megamoe"
k="$m/csrc/kernels/mega_moe"
sdk=$(cd "${ASCEND_HOME_PATH:?source CANN first}" && pwd)
catlass=$(cd "${CATLASS_ROOT:-$repo/third-party/catlass}" && pwd)
test -f "$catlass/include/catlass/catlass.hpp"
mkdir -- "$out"
cd "$out"
# Stop before the first function that requires a FusedTrain instance.
src="$k/stage/mega_moe_w8a8_unpermute_backward.hpp"
grep -q '^__aicore__ inline void FusedTrain::CombinePipelined' "$src"
awk '/^__aicore__ inline void FusedTrain::CombinePipelined/ {exit} {print}' "$src" > reduce.hpp
grep -q 'void ReduceSharedDxToken(' reduce.hpp
common="$sdk/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common"
cc="$sdk/tools/bisheng_compiler/bin/bisheng"
args=(-O2 -std=c++17 -fPIC -xasc --npu-arch=dav-3510 --cce-auto-infer-kernel-type=false --cce-auto-sync=off
-DL2_CACHE_HINT -DASCEND_DEEPEP_DIRECT_TENSOR_INPUT=1 -DASCEND_DEEPEP_DISABLE_MEGA_MOE_EXCEPTION_DUMP=1 -DENABLE_TENSOR_API
-DNOT_DYNAMIC_COMPILE -DHIGH_PERFORMANCE=1 -DDETERMINISTIC_MODE=0 -DCATLASS_ARCH=3510
-DDEEPEP_MEGAMOE_TRAIN_ONLY=1 -DDEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE=0
-I. -I"$repo" -I"$m/csrc" -I"$k" -I"$catlass/include" -I"$catlass/examples/common"
-I"$sdk/include" -I"$sdk/pkg_inc" -I"$sdk/include/experiment/runtime" -I"$sdk/pkg_inc/runtime"
-I"$sdk/include/op_common" -I"$sdk/pkg_inc/op_common" -I"$sdk/compiler/ascendc/act" -I"$sdk/aarch64-linux/asc/atcos"
-I"$common" -I"$common/tensor_api" -I"$common/tensor_api/include" -I"$m" -I"$k/common" -I"$sdk/pkg_inc/runtime/runtime"
-I"$sdk/aarch64-linux/include" -I"$sdk/aarch64-linux/pkg_inc" -I"$sdk/aarch64-linux/pkg_inc/runtime" -I"$sdk/aarch64-linux/asc/include"
-I"$sdk/compiler/tikcpp" -I"$sdk/compiler/tikcpp/tikcfw" -I"$sdk/compiler/tikcpp/tikcfw/interface" -I"$sdk/compiler/tikcpp/tikcfw/impl")
for hdr in "$sdk"/{compiler,aarch64-linux}/tikcpp/tikcfw/lib/ascendc_api_version.h; do
    if [[ -f "$hdr" ]]; then
        api=$(awk '/^#define ASCENDC_API_VERSION [0-9]+/ {print $3}' "$hdr")
        if [[ -n "$api" ]]; then args+=("-DASCENDC_API_VERSION=$api"); fi
        break
    fi
done
"$cc" "${args[@]}" -DMEM_EXPERTS="$experts" -c "$here/probe.cpp" -o probe.o
"$cc" -shared --cce-fatobj-link probe.o -L"$sdk/lib64" -lruntime -lascendcl -o probe.so
sha256sum "$k/catlass_gmm/mega_moe_w8a8_catlass_backward.hpp" "$k/common/mega_moe_w8a8_wgrad_schedule.hpp" \
    "$here/probe.cpp" "$here/build.sh" reduce.hpp probe.so | awk '{n=split($2,a,"/");print $1"  "a[n]}' > SHA256SUMS
cat SHA256SUMS
