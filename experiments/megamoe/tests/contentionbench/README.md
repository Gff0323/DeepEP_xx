# dW1 与 dX Unpermute 的单卡访存竞争

在同一块 Ascend 950DT 上保持 dW1 工作量、地址与分核不变，只改变 AIV 对 dX 的还原方式。**两段读取把 dW1 平均尾点增量从 39.25 µs 降至 8.68 µs，但使 Unpermute 自身的时间跨度中位数从 135.50 µs 增至 291.56 µs。** 只有剩余 dW1 足够长时，延长的还原阶段才容易被覆盖。

本目录独立构建。数据来自历史单卡干预，未加入 dP、X 重传、网络、共享专家计算或副本梯度归主。训练级结果见 [Native EP32 对照](../../../../benchmarks/data/native-ep32-contention/README.md)。单卡损失系数仅用于对应配置的局部建模。

## 用已有数据复算

在仓库根目录执行，需要 Python 3.11+ 和 NumPy。测试另需 pytest。

```bash
bench=experiments/megamoe/tests/contentionbench
python "$bench/report.py"
python "$bench/report.py" --profile flow
python -m pytest -q "$bench"
```

`data/` 只保留逐轮相对时间、模式编号、区组序号与摘要。每份 JSON 含 dW1 和 dX 的 SHA-256、原采样文件摘要、CSV 摘要与形状。导出前核对前后校验、核号、模式、每个专家的时序和采样顺序。离线复算可核对 CSV 与分组，无法凭摘要重新验证原始输出张量。

### 六专家 dW1 尾段与读节奏

`flow` 取自 lossN2A。Native `f14e8bed` 均衡训练的 E2–E7 未预借，E2 开始至还原启动间隔的跨卡中位数为 181.385 µs。探针在 180 µs 启动还原，负对照在 1200 µs 启动。以 30 个区组形成 15 对随机正反序，每区组每项一次。dW1 单独执行时 AIC 总跨度 P50 为 745.047 µs。

| 处理方式 | AIV 跨度 P50 (µs) | dW1 尾点平均增量 (µs) | 重叠期间尾点损失 | 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 全速恢复，32 核 | 135.50 | 39.25 | 28.79% | 28.48%–29.13% |
| 分两段仅读，32 核 | 246.06 | 19.24 | 7.82% | 7.62%–8.02% |
| 分两段恢复，32 核 | 291.56 | 8.68 | 2.98% | 2.83%–3.12% |
| 分四段恢复，32 核 | 400.41 | 3.11 | 0.78% | 0.70%–0.86% |
| 分两段恢复，无重叠 | 215.89 | −0.015 | 不适用 | 不适用 |

每行 8 路 BF16 共 56 KiB，另读共享结果 7 KiB，写 7 KiB。拆段只拆 56 KiB 的路由输入，每段用本核 MTE2→标量事件等待完成。仅读可以更集中地发起请求，不能把仅读、计算、写回的代价直接相加。

### 四专家拆项

`memup` 取自早期 E4–E7 的 ab2 记录，延迟 126 µs，32 个独立随机区组。保留原 17 种模式中的 6 组对照，保留它们在区组内的顺序。下表是整个单卡探针的 Event，数据与六专家实验分开统计。

| AIV 工作 | Event P50 (µs) | dW1 尾点平均增量 (µs) |
| --- | ---: | ---: |
| 空闲 | 513.80 | 0 |
| 只读 MTE2 | 558.23 | 44.42 |
| 只算 VF | 515.44 | 1.13 |
| 只写 MTE3 | 515.30 | 1.00 |
| 32 核完整恢复 | 550.95 | 36.96 |
| 64 核完整恢复 | 566.64 | 52.80 |

### 计算口径

- `aic_us` 从最早 AIC 开始到最晚 FIX 完成，`aiv_us` 从最早活动 AIV 开始到最晚活动 AIV 完成。`overlap_us` 为两段跨度的交集。原始计数按该设备 1000 ticks/µs 换算。
- `tail_delta_us` 先在每个区组内以处理组 AIC 跨度减去空闲组，再取均值。`tail_loss` 为这些差值之和除以处理组重叠时长之和，不能用两个 P50 直接相减。无重叠时返回 `null`。
- `lane_us` 是 32 个 AIC 各自时长的均值。`lane_overlap_us` 先对活动 AIV 区间取并集，再与每个 AIC 区间求交，最后对 32 核取均值。`lane_loss` 用这两个量按相同方法计算。报告中的 95% 区间按区组或镜像对自助抽样 6000 次，不把同一卡的核当独立样本。

## 独立采集入口

只在有相应设备和配套 CANN、CATLASS、Torch 与 torch_npu 的环境运行。下面给出日后复测命令。此次整理仅复算历史数据，合并后的探针尚未重新编译或上卡。构建和输出目录必须是新目录。设置 `DEVICE` 为已分配的逻辑卡号，必要时用 `CATLASS_ROOT` 指定依赖。

```bash
bench=experiments/megamoe/tests/contentionbench
profile=flow  # 或 memup
bash "$bench/build.sh" "build-$profile" "$profile"
python "$bench/run.py" --build "build-$profile" --profile "$profile" --device "$DEVICE" --out "out-$profile"
python "$bench/report.py" --profile "$profile" --data "out-$profile"
```

- 探针固定为 P2 Small，H3584、F1792、Top8、每专家 K4096。每个专家由 32 AIC 执行 196 个 256×256 的完整 K 输出块，沿用原专家编号的任务轮转。使用训练的 `RunWeightRange`，构建时从训练头文件提取 `ReduceSharedDxToken<true>` 到构建目录的 `reduce.hpp`。不进入训练 wheel。
- 模式低三位依次控制 MTE2、VF、MTE3。脚本内置上表模式。四专家新采集只运行选出的六项，和原 17 项的相邻负载不同。新采集均在逐项校验后预热 5 轮，单卡同步后间隔 2 ms，等待不计入 Event。采样前后所有模式以空闲对照校验完整 FP32 dW1 摘要，完整还原模式另与 CPU 参考逐 bit 比较 dX。参考保持 TopK 的 FP32 左折、BF16 舍入与共享结果相加顺序。这只检查干预是否改变结果，不覆盖训练整核的分布式精度验收。
- `build.sh` 写出所用训练头、还原片段及二进制摘要。新采集在输出目录保留原始记录和复算用 CSV/JSON。分享时只选本目录示例对应的脱敏 CSV 和 JSON。
