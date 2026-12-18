# MegaMoE 整网训练接入配置

整网训练使用 `xixing-321/DeepEP` 的 `train-w8a8`。**编译时开启 UDMA，关闭设备打点。入核同步默认关闭，运行时可开启。** 同一训练作业的所有节点使用同一个 wheel。W8A8 训练的矩阵流水由编译期策略确定，无需额外调优参数。

## 1. 构建正式 wheel

在 Linux / Ascend 950 上，先激活整网实际使用的 Python ≥ 3.11、Torch 和 torch_npu 环境，再加载 **CANN 9.2.0**。

```bash
git clone --branch train-w8a8 https://github.com/xixing-321/DeepEP.git
cd DeepEP
git rev-parse HEAD  # 记录本次构建的提交
source /path/to/cann/set_env.sh

env \
  DEEPEP_BUILD_MEGAMOE=ON \
  DEEPEP_MEGAMOE_UDMA=ON \
  DEEPEP_MEGAMOE_TIMER=OFF \
  DEEPEP_MEGAMOE_TIMER_DETAIL=OFF \
  DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE=0 \
  PYTHON="$(command -v python)" \
  bash experiments/megamoe/scripts/build.sh
```

- 定位 BF16 或 W8A8 训练入核偏差时，启动前为所有 EP rank 统一设置 `DEEPEP_MEGAMOE_LAUNCH_BARRIER=1`（也接受 `ON`）。正式 wheel 会在前向和反向 kernel 发射前把 SHMEM barrier 加到同一计算流。启用时各 rank 必须按相同顺序调用算子。单算子验证时，`--kernel-benchmark device` 在采样时开启设备同步，`host` 在采样时关闭设备同步。采样结束后均恢复原环境。
- `build.sh` 会构建并安装 `dist/build-*/ascend_deepep-*.whl`，以日志里的 `[BUILD] Installed` 为准。脚本默认关闭 Timer。
- 脚本按依赖锁准备 **SHMEM `89b76a2` 及双 QP 补丁**和 **CATLASS `2b4bd7c`**。升级时重新构建 SHMEM SDK 和 wheel。选择外部 SDK 时，`SHMEM_ROOT` 须指向含同一锁定补丁的 SDK，`CATLASS_ROOT` 指向锁定版本。训练进程统一加载 wheel 自带的 SHMEM。

## 2. 确认训练 worker 加载的 wheel

在实际启动训练的 Python 环境执行。脚本只加载扩展和读取构建信息。

```bash
python -I - <<'PY'
import json
from pathlib import Path

import deep_ep
import torch
import torch_npu
from deep_ep_experimental.megamoe.api import _extension

C = _extension()
info = json.loads(Path(deep_ep.__file__).with_name('_build_info.json').read_text())
build = info['megamoe']

assert build['enabled'] and build['udma']
assert not build['timer'] and not build['timer_detail']
assert str(build['bf16_forward_schedule']) == '0'
assert hasattr(C, 'training_udma_qps')
assert not C.timer_enabled
assert (C.bf16_default_udma_stages, C.w8a8_default_udma_stages) == (31, 31)
assert info['shmem']['revision'] == '89b76a211a5229c55f14b86c3f90499c56d98885'
assert any(patch['kind'] == 'deepep-release' for patch in info['shmem']['source_patches'])
assert build['catlass'] == '2b4bd7cbf7e67ebab23d7d5a99d472c83f90d9a1'

print('MegaMoE:', C.__file__)
print('Torch / torch_npu:', torch.__version__, torch_npu.__version__)
print('SHMEM / CATLASS:', info['shmem']['revision'], build['catlass'])
print('Training masks, BF16 / W8A8:', C.bf16_default_udma_stages, C.w8a8_default_udma_stages)
PY
```

## 3. 整网运行参数

构造 `SymmBuffer` 时省略五个通信参数，即采用以下正式训练默认值。框架配置里已有这些字段时，核对是否覆盖了默认值。各 EP rank 使用一致的配置。

| 训练类型 | 默认 mask | 前向 Dispatch X | 前向 Combine Y | 反向重传 X | 反向 Dispatch dY | 反向 Combine dX |
|---|---:|---|---|---|---|---|
| BF16 | 31 | UDMA | UDMA | UDMA | UDMA | UDMA |
| W8A8 | 31 | UDMA | UDMA | UDMA | UDMA | UDMA |

以上是远端传输。`DEEPEP_MEGAMOE_UDMA=OFF` 的构建对应全 MTE。

W8A8 的五段传输调优 `DEEPEP_MEGAMOE_W8A8_UDMA_TUNING` 和调度优化 `DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE` 只接受 `0` 或 `1`，默认均为 `1`。切换时同一 EP 组的所有 rank 必须统一设置并一起重启，避免收发两端的数据布局不一致。详见[训练通信配置](../../experiments/megamoe/docs/w8a8-training-framework-integration.md)。

P1 W8A8 EP64 跑分入口也默认用 mask 31。训练实例自动按双端实际可用端口分配独占 QP。例如 32 个 QP、6 口和 2 口的双 CLOS 拓扑会分成 24 和 8。其他拓扑沿用 SHMEM 原路由。

### W8A8 反向 dY 行量分配

`SymmBuffer(backward_dispatch_qp_weights="auto")` 在 SHMEM 建链后自动读取本进程选中的物理 QP 路由，并为反向计划保留权重。只在已设置 `ranks_per_node`、EP 大于本地 QP 数、dY 走 UDMA、路由 Gate/Up 使用 BF16 或 MXFP8 保存且 `dispatch_bf16=False` 时生效。同节点 dY 仍均分。

在各节点启动训练进程前，给锁定版本的 SHMEM 配置本机独立日志目录。框架侧传 `"auto"` 即可，独立验证入口用 `--backward-dispatch-qp-weights auto`。

```bash
export SHMEM_LOG_LEVEL=INFO
export SHMEM_LOG_TO_STDOUT=0
export SHMEM_LOG_PATH="$(mktemp -d)"
```

自动模式按端口数估算平面相对带宽，再均分给使用该平面的 QP。因此端口数只能作为初始权重，实际吞吐仍需验证。缺少路由记录、同一 rank 的跨机 peer 映射不一致、权重全等或配置不适用时，该 rank 沿用原调度。开启 Python INFO 日志可查看本 rank 是否获得权重。也可以直接传入按物理 QP 编号排列的已核验权重，长度为 `training_udma_qps()`。省略参数时沿用原调度。

当前 BF16 和 W8A8 训练均默认以 BF16 保存路由和共享 Gate/Up。复现早期 P1 的 W8A8 路由压缩实验时，显式传 `gmm1_save_type="mxfp8"`。整网按模型实际 shape、保存策略和路由负载配容量。

| 项目 | BF16 | W8A8 |
|---|---|---|
| 训练入口 | `bf16_mega_moe` | `fp8_fp4_mega_moe` |
| `SymmBuffer` | `mma_type="bf16xbf16", need_grad=True` | `mma_type="fp8xfp8", need_grad=True` |
| 路由 Gate/Up | `gmm1_save_type="bf16"` | `gmm1_save_type="bf16"` |
| 共享专家 | `num_shared_experts=1`，传共享 W1/W2 | `num_shared_experts=1, shared_precision="mxfp8"`，传共享 W1/W2 |
| 共享 Gate/Up 与 X 重传 | `save_shared_gate_up=True, save_dispatched_x=False` | `save_shared_gate_up=True, save_dispatched_x=False, dispatch_bf16=False` |

- 按 P1 的全融合路径接入时，`shared_backward` 和 `dispatch_rebuilder` 留空，由反向 kernel 处理共享梯度和 X 重传。框架侧若已有共享反向或重传流程，按该 microbatch 登记相应回调，由回调提供结果，避免重复执行。
- `max_recv_tokens` 要覆盖最繁忙 EP rank 的实际接收行数。P1 均衡、每卡 4096 token、TopK8 时为 32768 行。真实路由下用整网的接收峰值配置。
- 每机 8 个 EP rank 且按节点连续编号时，传 `ranks_per_node=8`。其他分组布局用 `0`。
- W8A8 路由权重用 `prepare_w8a8_weights(w1, w2, weight_quant="2d")` 准备，通过 `prepared_weights=` 传给算子。框架可在同一权重版本内复用量化结果，参数更新后重新准备。

构建与运行依据见 [MegaMoE README](../../experiments/megamoe/README.md) 和 [依赖锁](../../dependencies.lock.json)。
