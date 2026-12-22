# 200B EP32 整网接入与 FP32 dW 性能验收

日常迭代和整网交付统一使用 `feature/megamoe-flexbal-w8a8` 的 `flexbal_train` 构建，调用 `SymmBuffer`。保留 `flexbal_dev` 供固定 BF16、零裁剪的单层对照。构建脚本未指定模式时仍默认 `full`。

**当前状态**　算子提交 `00bfa0b` 已完成 Timer OFF 冷编译和四机无设备导入，`bdf203b` 增加 P50 回放协议。尚未完成 32 卡精度、性能和 256 卡整网训练验证。下述传输标志是代码预期值，不能当作实测结果。

## 1. 在训练环境构建

从仓库根目录执行。先加载目标 CANN 环境，确认当前 Python 已装整网使用的 torch 和 torch_npu。构建脚本会在当前环境安装 wheel。先前训练使用 Python 3.11、CANN 9.2.2，本次实验包使用 Python 3.12、CANN 9.2.1，不能将 cp312 包直接交给 cp311 训练环境。

```bash
git branch --show-current
git rev-parse HEAD
export DEEPEP_MEGAMOE_BUILD_MODE=flexbal_train
export DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_UDMA=ON
export DEEPEP_MEGAMOE_TIMER=OFF DEEPEP_MEGAMOE_TIMER_DETAIL=OFF
export DEEPEP_MEGAMOE_OBJECT_CACHE="$HOME/.cache/megamoe-train-cann92"
PYTHON="$(command -v python)" bash experiments/megamoe/scripts/build.sh
python - <<'PY'
import sys, torch, torch_npu
from deep_ep_experimental.megamoe import build_mode, _C
print(sys.version, torch.__version__, torch_npu.__version__, _C.__file__, build_mode())
assert build_mode() == "flexbal_train" and not _C.timer_enabled
PY
```

在每台机器核对 wheel 哈希、导入路径和模式。日常修改保留同一源码路径和 build 目录，重复执行构建命令。对象缓存使用私有绝对路径，切换工具链时隔离目录。更多说明见[增量编译](../README.md#增量编译)。

## 2. 对齐整网调用

| 项目 | 约定 |
|---|---|
| 并行与输入 | 256 卡分成 8 个 EP32 组，每组 4 机 × 8 卡。TP1、PP1、CP8，微批 2、序列 16384，每卡 4096 token |
| 模型 | H3584、F1792、E256、Top8、每卡 8 个主专家、1 个同宽共享专家 |
| 路由 | Device MoonEP、proportional、动态副本。传 `max_recv_tokens=None`，核对自动推导为 37888 行，按分配后容量检查 |
| 数值 | BF16 master，MXFP8 2D 权重，路由 GateUp 保存 MXFP8，共享 GateUp 保存 BF16。传 `activation_clamp=10.0`，由框架对路由权重乘 2.5 一次 |
| 梯度 | 显式传 `weight_grad_dtype=torch.float32`，`weight_grad_out` 依次给出 routed W1/W2、shared W1/W2 四个 FP32 目标。逐项检查 dtype，框架梯度累积精度不能证明算子 dW 精度 |
| 传输 | 前向 X、Y 和反向 X、dY、dX 五段 UDMA，副本 W1 搬运用 MTE。共享计算和 X 重传融合 |

**37 层复用槽 0。** 创建缓冲区时设 `symmetric_weight_layers=1`。每层前向用 `prepare_w8a8_weights(..., symmetric_layer=0, phase="forward", shared_weights=shared)`。反向通过 `backward_weights_provider` 恢复该层对应权重，使用 `phase="backward"` 并返回 `(snapshot, None)`。闭包绑定该层权重和版本，避免逆序反向取到最后一层。多层接入先验证 F1 → F2 → B2 → B1。完整调用见[框架接口](w8a8-training-framework-integration.md)和[单层回放代码](../scripts/p50/worker.py)。

## 3. 检查实际选路

正式训练在启动脚本中设置 `DEEPEP_MEGAMOE_LAUNCH_BARRIER=0`，清除历史 `DEEPEP_MEGAMOE_FLEXBAL_FWD_*`、`DEEPEP_MEGAMOE_FLEXBAL_BWD_*`、`DEEPEP_MEGAMOE_FLEXBAL_DISABLE` 等消融覆盖，使用自动流水策略。完成一次对应前反向后，在同一训练进程、下一次调用之前记录以下值。

```python
from deep_ep_experimental.megamoe import _C
print("pipeline", _C.flexbal_pipeline_masks())
print("forward", _C.flexbal_forward_transport_flags())
print("backward", _C.flexbal_backward_transport_flags())
```

| 200B EP32 P50 配置 | 前/反流水 mask | 前向 flags | 反向 flags |
|---|---|---:|---:|
| `a86d917` 基线 | 31 / 15 | 14839 | 2494980 |
| `00bfa0b` 候选 | 31 / 15 | 16119 | 2208527 |

这些值只用于核对。出现差异先查实际 wheel、环境覆盖、保存布局、权重注册和重算设置，避免强填掩码掩盖错误。

- [前向](../csrc/forward.cpp)允许目标形状的裁剪调用使用 B 版调度，批量保存继续写裁剪掩码。
- [反向](../csrc/kernels/mega_moe/mega_moe_w8a8_backward.hpp)在主核外准备共享 dY、Xᵀ、dYᵀ 及 scale，主核内保留共享 dX Gate/Up 合并累加。满足布局及就绪条件时复用 Xᵀ 条带、dW1 提前计算和整行 dX 发送。
- [传输策略](../csrc/w8a8_udma_policy.hpp)复用 dP 交接、重叠与归主调度，FP32 归主使用已有的浮点分块累加。BF16 专用 SUM 位保持关闭。重算、转置梯度和不满足条件的输入保留原有分支。

## 4. 用同一个控制端跑 A/B

按 [P50 部署说明](../scripts/p50/README.md)准备两份站点配置。两次都用包含 `bdf203b` 的控制端，`candidate.build_mode` 填 `flexbal_train`，分别锁定各自 wheel 的 commit、tree、perf_release。顶层 `train_policy` 基线填 `fp32_baseline`，候选填 `fp32_replay`。使用 device planner、auto pipeline 和同一份 P50-corr 冻结路由，SHA256 前缀为 `6f80711c`。

```bash
# BASE_CONFIG 和 NEW_CONFIG 指向两份配置，NODES 为同一组四个空闲节点，按 rank 顺序用逗号连接。
set -e
for cfg in "$BASE_CONFIG" "$NEW_CONFIG"; do
    P50_CONFIG="$cfg" python experiments/megamoe/scripts/p50/controller.py --nodes "$NODES" --model 200b --probe --probe-kind perf
done
for cfg in "$BASE_CONFIG" "$NEW_CONFIG"; do
    P50_CONFIG="$cfg" python experiments/megamoe/scripts/p50/controller.py --nodes "$NODES" --model 200b --perf-only
done
```

- 单层回放使用 BF16 TopK 权重和 FP32 dW。每 rank 核对输出、计数、dX、dP 和四组 dW 共八项，验证物理分配，未拆分专家 dW 相对 L2 上限 2%。通过后再预热 5 次、采样 30 次。
- 完整 Event 关闭启动屏障，包含槽 0 权重准备、provider 和共享外移量化。独立主核 profiler 保留启动对齐。每轮先同 rank 配对 F+B，再取 32 卡最大值，报告 P50/P95 和 MFU。历史 BF16 预注册路径不作 FP32 收益基线。
- 实际 37 层的权重生命周期、跨层并发和动态路由仍需整网单独验证。

## 5. 首次构建证据

两版使用 Ascend 950、8 CPU、Timer OFF、空构建目录和禁用对象缓存。基线 441.47 秒，候选 372.57 秒，CPU 节点不同，不能据此归因加速。候选 CMake 无改动重建 1.04 秒，仅触发 Host forward.cpp 重编 16.78 秒，两次均未重编设备对象。这两项不含重新打包和安装。

两版四节点无设备探测均通过，预估对称窗口为每卡 1120 MiB。未实测 NPU 精度、耗时或 MFU。
