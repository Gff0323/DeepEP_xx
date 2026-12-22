# 200B EP32 整网接入与 FP32 dW 性能验收

**日常优化和整网交付统一用 `flexbal_train` + `SymmBuffer`。** 200B P50-corr 采用完整 FP32 路由权重、BF16 路由和共享 GMM1 保存、四份 FP32 dW、clamp 10。矩阵计算仍使用 MXFP8 W8A8。

构建模式和精度分开配置。省略构建模式仍会编译 `full`。`flexbal_dev` 可作[单层预注册对照](flexbal_train.md)，不能覆盖多层反向权重回调。下文对照版本为万豪分支 `9ce76a87`，调度标志源自代码和主机选路检查。没有新版 EP32 或 256 卡整网成绩。

## 1. 在训练环境构建

从仓库根目录执行。先加载目标 CANN 环境，确认当前 Python 已装整网使用的 torch 和 torch_npu。构建脚本会在当前环境安装 wheel。先前训练使用 Python 3.11、CANN 9.2.2，本次实验包使用 Python 3.12、CANN 9.2.1，不能将 cp312 包直接交给 cp311 训练环境。

```bash
git branch --show-current
git rev-parse HEAD
export DEEPEP_MEGAMOE_BUILD_MODE=flexbal_train
export DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_UDMA=ON
export DEEPEP_MEGAMOE_TIMER=OFF DEEPEP_MEGAMOE_TIMER_DETAIL=OFF
# 以下以 9.2.1 为例，换工具链请改目录。
export DEEPEP_MEGAMOE_OBJECT_CACHE="$HOME/.cache/megamoe/flexbal_train/cann-9.2.1"
PYTHON="$(command -v python)" bash experiments/megamoe/scripts/build.sh
python - <<'PY'
import sys, torch, torch_npu
from deep_ep_experimental.megamoe import build_mode, _C
print(sys.version, torch.__version__, torch_npu.__version__, _C.__file__, build_mode())
assert build_mode() == "flexbal_train" and not _C.timer_enabled and not _C.timer_detail_enabled
PY
```

在每台机器核对 wheel 哈希、导入路径和模式。日常修改保留同一源码路径和 build 目录，重复执行构建命令。对象缓存使用私有绝对路径，切换工具链时隔离目录。更多说明见[增量编译](../README.md#增量编译)。

## 2. 对齐整网调用

| 项目 | 约定 |
|---|---|
| 并行与输入 | 256 卡分成 8 个 EP32 组，每组 4 机 × 8 卡。TP1、PP1、CP8，微批 2、序列 16384，每卡 4096 token |
| 模型 | H3584、F1792、E256、Top8、每卡 8 个主专家、1 个同宽共享专家 |
| 路由 | Device MoonEP、proportional、动态副本。传 `max_recv_tokens=None`，核对自动推导为 37888 行，按分配后容量检查 |
| 权重和激活 | BF16 master，MXFP8 2D 权重，`gmm1_save_type="bf16"`、`shared_gmm1_save_type="bf16"`，`activation_clamp=10.0` |
| 路由权重 | 保留 FP32 值，框架对路由权重只乘一次 2.5。若 router 已缩放，直接传入。避免先经 BF16 舍入再转回 FP32 |
| 梯度 | 显式传 `weight_grad_dtype=torch.float32`，`weight_grad_out` 依次给出 routed W1/W2、shared W1/W2 四个 FP32 目标。逐项检查 dtype，框架梯度累积精度不能证明算子 dW 精度 |
| 传输 | 前向 X、Y 和反向 X、dY、dX 五段 UDMA，当前外置共享反向路径的副本 W1ᵀ 用 MTE。共享计算和 X 重传融合，`save_dispatched_x=False` |

**37 层复用槽 0。** 创建缓冲区时设 `symmetric_weight_layers=1`。每层前向用 `prepare_w8a8_weights(..., symmetric_layer=0, phase="forward", shared_weights=shared)`。反向通过 `backward_weights_provider` 恢复该层对应权重，使用 `phase="backward"` 并返回 `(snapshot, None)`。闭包绑定该层权重和版本，避免逆序反向取到最后一层。多层接入先验证 F1 → F2 → B2 → B1。完整调用见[框架接口](w8a8-training-framework-integration.md)和[单层回放代码](../scripts/p50/worker.py)。

前向和反向各注册 4 个路由权重及 scale 平面。先核对回调是否实际执行，再检查输出。每次反向覆盖写入本层 `weight_grad_out`，主梯度累加由框架处理。BF16 叶子参数的 `.grad` 不反映原生 dW 写回精度。多流场景见[槽位复用指南](flexbal-weight-slot-reuse-framework-guide.md)。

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
| 原版 `9ce76a87`，双 BF16 保存，FP32 路由和 dW | 31 / 15 | 14839 | 2494980 |
| 适配版，同样的数值配置 | 31 / 15 | 15607 | 2208527 |
| 适配版，改用 MXFP8 保存路由 Gate/Up | 31 / 15 | 16119 | 2208527 |

这些值只用于核对。出现差异先查实际 wheel、环境覆盖、保存布局、权重注册和重算设置，避免强填掩码掩盖错误。

- [前向](../csrc/forward.cpp)可在非零 clamp 下使用完整流水。BF16 保存不需要 MXFP8 批量量化，故前向标志少了 `kFlexSaveBatch`（512）。不可强开该位。
- [反向](../csrc/kernels/mega_moe/common/mega_moe_w8a8_backward_params.hpp)判断已保存 Gate/Up、外置共享 dY、Xᵀ、dYᵀ 及 scale、非转置 dW 等实际条件。满足时复用 Xᵀ 条带、dW1 提前计算、整行 dX 发送和共享 dX 合并累加。共享量化的耗时仍计入完整 Event。
- [传输策略](../csrc/flexbal_train_policy.hpp)启用 dP 交接与重叠，FP32 dW 按块累加、复用归主列表，保持 BF16 专用 SUM 关闭。此配置不启用副本 dW GET。其他布局可能选用混合 W1ᵀ 预取和备用 QP 归主，不能要求所有 EP 使用相同标志。

## 4. 用同一个控制端跑 A/B

按 [P50 部署说明](../scripts/p50/README.md)先将更新后的控制器和入口同步到 Share，准备两份站点配置，`candidate.build_mode` 均为 `flexbal_train`，分别绑定对应 commit、tree、wheel SHA 和独立发布目录。使用**同一份更新后的控制器**、同序四机、同一份冻结 P50-corr 路由（SHA256 前缀 `6f80711c`）和相同的设备端比例规划。基线、候选的选项描述预期行为，不会强制改写内核掩码。

```bash
# 从仓库根目录执行。BASE_CONFIG、NEW_CONFIG 使用绝对路径，NODES 为逗号分隔的四个同序节点。
set -e
for mode in probe perf; do
    if [ "$mode" = probe ]; then opts=(--probe --probe-kind perf); else opts=(--perf-only); fi
    P50_CONFIG="$BASE_CONFIG" bash experiments/megamoe/scripts/p50/p50.sh --nodes "$NODES" --model 200b \
        --train-policy fp32_bf16_baseline --production-policy "${opts[@]}"
    P50_CONFIG="$NEW_CONFIG" bash experiments/megamoe/scripts/p50/p50.sh --nodes "$NODES" --model 200b \
        --train-policy fp32_bf16_replay --production-policy "${opts[@]}"
done
```

- 先检查固定路由、物理分配、每个 rank 的 Y、counts、dX、dP 和四份原始 dW，未拆分专家 dW 相对 L2 上限为 2%。同输入、同放置两版还需逐项比较 32 × 8 份输出摘要。上面示例产生一对结果，正式使用 [比较工具](../scripts/p50/compare.py) 评估性能需至少三对独立结果。独立参考误差与两版逐 bit 一致是两项检查。
- 预热 5 轮、采样 30 轮。独立主核采样中，前向和反向各自执行本卡同步、等待 2 ms、EP 组 barrier 和同流入核对齐。只计目标 kernel 的设备时长。前向、反向分别逐轮取最慢 rank，合计先同轮同 rank 相加再取最大值。报告 P50、P95 和按 864 TFLOP/s/卡计算的 MFU，计入共享专家。
- 完整 Event 关闭启动屏障，包含槽 0 权重准备、provider 和共享外移量化。整网不加 2 ms。独立 Timer 使用同一场次的 `--timer-only --reference "$RUN_ID"` 采集。
- 历史 `fp32_baseline` 和 `fp32_replay` 采用 BF16 路由权重和 MXFP8 路由保存。历史单层预注册还使用 78080 行容量和 1.0 缩放。两者都不能作为上表的同精度基线。实际 37 层权重生命周期、跨层并发和动态路由仍需整网验证。

## 5. 历史证据边界

旧版 `a86d917` 和 `00bfa0b` 在不同 CPU 节点的 Timer OFF 冷编译分别为 441.47 秒和 372.57 秒，四机无卡导入通过。旧包对称窗口估算为 1120 MiB。更换路由精度、保存类型或容量后，应重新核对当前包的窗口和工作区。上述数据不能用于推算本次收益。
