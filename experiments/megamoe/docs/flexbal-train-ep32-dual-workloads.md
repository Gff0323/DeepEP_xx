# FlexBal W8A8 200B EP32 双场景迭代与验收

## 每次优化跑两套冻结输入

| 场景 | 重点覆盖 | 冻结路由 | 路由 SHA256 前缀 | 设备放置摘要前缀 |
|---|---|---|---|---|
| P50-corr | 中等偏载、连续性较好的路由和常见副本归主 | p50/routes/dev_p50_corr.npy | 6f80711c | 21e0458c |
| VLM15-S18 | 更大的物理专家、冷专家、大副本搬运及双角色卡的归主压力 | vlm15_s18/routes/vlm15_s18.npy | 19efb4d5 | c9ad65d9 |

两者分别用真实负载监控计数及整网采集到的角色分布约束生成冻结路由。逐 token Top8 与来源顺序为合成回放。P50 与 VLM 的均衡后峰值接收量接近，分别约 32,928 和 32,983 行。但 VLM 的最重物理专家为 24,433 行，P50 为 15,621 行。两套输入相互补充，不能跨场景计算代码加速比。

**后续开发也请用这两个场景各做一次同机 A/B。** 优先改由行数、数据就绪、通信压力和资源决定的通用路径。涉及选路、负载阈值或队列分工时，用 P90 补验较重偏载。涉及静态专家分配或 peer 顺序时，再选一个均衡、热点位置轮换或不同来源相关性的场景，验证收益不依赖固定 rank、专家 ID 和拓扑位置。

## 共享盘与复跑

- 冻结数据根目录为 `/mnt/share/z00956592/pangu200b-ep32/flexbal-benchmark/`。P50 的元数据在 `p50/meta/dev_p50_corr.npz`，VLM 的元数据在 `vlm15_s18/meta/vlm15_s18.npz`。元数据 SHA256 前缀分别是 `3079c483` 和 `136093ac`。
- 本轮构建、结果和打点在 `/mnt/share/z00956592/ep32-dual-baseline-20261223-3964da2/`。两个场景分别在 `p50/controllers/<commit>/results/<run_id>/` 与 `vlm15/controllers/<commit>/results/<run_id>/`。以 `source_lock.json` 里的 commit、tree、wheel SHA 和输入双哈希为准。重跑使用自己的结果根目录。
- P50 参考 [现有部署说明](../scripts/p50/README.md)。VLM 使用 [benchmark 的 VLM15-S18 部署说明](https://github.com/wanhaozhang/flexbal-benchmark/tree/main/vlm15) 中的 `stage.py`，由当前源码的 P50 控制器和当前 wheel 配置生成 VLM 控制器。复用上面已有的 VLM 数据目录，保留 P50 输入。两个场景使用同一源码和同一套 wheel。
- 选同一组按 rank 排序的四台空闲节点。每个场景先完成无卡 probe，再跑正式性能。别人正在用时让机。遇到 EP64 交接，释放本轮资源并重新核验后再跑。

```bash
# 从 DeepEP 仓库根目录运行。P50_CONFIG_PATH 与 P50_SITE_CONFIG 为当前版本各自的绝对路径。
set -eu
: "${NODES:?四个用逗号分隔的同序节点}" "${P50_CONFIG_PATH:?}" "${P50_SITE_CONFIG:?}" "${BENCHMARK_REPO:?}"
VLM_CTRL="$(mktemp -d)/vlm15"
python3 "$BENCHMARK_REPO/vlm15/stage.py" --p50 "$PWD/experiments/megamoe/scripts/p50"   --config "$P50_SITE_CONFIG"   --remote-dir /mnt/share/z00956592/pangu200b-ep32/flexbal-benchmark/vlm15_s18 --out "$VLM_CTRL"

run_perf() {
    python3 "$1" --nodes "$NODES" --model 200b --train-policy fp32_bf16_replay --production-policy --probe --probe-kind perf
    python3 "$1" --nodes "$NODES" --model 200b --train-policy fp32_bf16_replay --production-policy --perf-only
}
P50_CONFIG="$P50_CONFIG_PATH" run_perf experiments/megamoe/scripts/p50/controller.py
P50_CONFIG="$VLM_CTRL/vlm15.local.json" run_perf "$VLM_CTRL/controller.py"
```

两个站点配置均绑定当前实验的提交与 wheel。设置独立的 results 根目录，避免覆盖现有记录。补普通 Timer 用对应控制器和配置执行 `--timer-only --reference "$RUN_ID"`。引用同版本、同场景已经通过性能及撤场检查的运行。保留 32 rank 的原始数据和带等待事件的前后向 Perfetto。

## 验收和提交

- 每卡 M4096、H3584、F1792、256 全局专家、Top8、一个同宽共享专家。固定 `flexbal_train`、`fp32_bf16_replay`、Device MoonEP proportional、FP32 路由和 dW、BF16 双 GMM1 保存、clamp 10、scale 2.5、槽 0、五段 UDMA、容量 37,888。
- 检查设备物理放置与 CPU 对照、逐位 256/256、未拆分 dW 最大相对 L2 ≤ 2%。同一放置的 A/B 检查八项输出摘要一致。
- 快筛用 Timer OFF，候选与基线用相同预热和采样轮数，报告明确标注短测。优先复用已验证的发布包和无需重建的环境。候选有稳定收益后补正式 5 次预热、30 次采样。主核和完整 Event 分开列前向、反向和配对的 P50、P95、MFU。先同卡同轮配对，再取 32 卡最大。每卡峰值口径 864 TFLOP/s，计共享专家。两场景的前向和反向主核各自以 85% 为目标。
- 任一场景明确受益、另一场景无显著回退且精度通过时，可以提交。回退超过 0.5% 或收益接近自然波动先复测。报告应指出收益涉及的等待或数据搬运，并检查完整 Event 有没有增加。
- 每次附本次精度、性能、对照 commit、用机与日志位置。推送前重新拉取远端，在独立工作树整合同事提交，解决冲突，复测受影响路径，再普通推送并回读远端。

## 首轮同机基线

2026-12-23，四机同序 lab11 5、6、7、8，源码 `3964da2674314d9ad677bdce9dcd25a17798b0f2`。精度均为 256/256，设备放置与 CPU 对照一致。以下均为 Timer OFF 的 30 轮正式结果。时间单位为 ms。

| 场景 | 主核 F / B / F+B P50 | 主核 F / B / F+B P95 | 主核 F / B / F+B MFU | 完整 Event F / B / F+B P50 | 完整 Event F / B / F+B P95 | 最大未拆分 dW L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P50-corr | 1.9952 / 4.4425 / 6.4350 | 2.0084 / 4.5092 / 6.4952 | 82.41% / 74.02% / 76.65% | 4.1627 / 5.2739 / 9.4344 | 4.4618 / 5.3094 / 9.7149 | 1.1204×10⁻⁶ |
| VLM15-S18 | 2.0569 / 4.9863 / 7.0331 | 2.0716 / 5.0849 / 7.1262 | 79.94% / 65.95% / 70.13% | 4.3156 / 5.7997 / 10.1111 | 4.5495 / 5.8657 / 10.3090 | 1.2971×10⁻⁶ |

在本页的共享根目录下按运行 ID 获取结果。

| 场景 | Timer OFF 运行 ID | Timer ON 运行 ID |
|---|---|---|
| P50-corr | `20261222T164944Z-ep32-p50-200b-aed550c146665812` | `20261222T170246Z-ep32-p50-200b-f727982e000de809` |
| VLM15-S18 | `20261222T165514Z-ep32-vlm15-s18-200b-c10c08b926e38c70` | 另行在同机用对应正式结果补采 |
