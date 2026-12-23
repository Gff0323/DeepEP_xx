# Native EP32 的 dW1 与 Unpermute 竞争标定

P2 Small 均衡训练中，在同核组执行 Unpermute 时，固定单段读对应的 dW1 **重叠期有效吞吐损失为 30.63%**，固定双段且每段等待为 **2.58%**。只在实际交叠区间应用这一损失，整核收益还取决于 Unpermute 自身耗时及其他卡的尾部。

## 离线复算

仓库根目录用 Python 3.10+ 和 NumPy 执行以下命令。脚本只读当前目录，不加载训练包。

```bash
python -B benchmarks/data/native-ep32-contention/verify.py
```

NL27T 是 Timer 诊断包。M4096、H3584、F1792、E256、Top8、1 个共享专家、FP32 dW。32 卡各 27 帧，包含 3 帧自适应和以下 6 档各 4 帧。每次只调整 Unpermute 的读取方式或开始时刻。以每卡最早 kernel 标记为时间原点，时间戳按 1,000 cycles/µs 换算。

| 固定读取方式 | 常规／延后约 160 µs／延后约 1,300 µs | 常规相对无交叠 | 160 µs 相对无交叠 |
|---|---|---:|---:|
| 单段 | 1 / 5 / 3 | 30.633% | 30.371% |
| 两段，每段等待 | 2 / 6 / 4 | 2.576% | 2.417% |

- [source.json](source.json) 保存采样顺序和摘要。[windows.csv](windows.csv) 含 864 个 rank × 帧窗口。[dw1.csv.gz](dw1.csv.gz) 仅含 221,184 行匿名分段记录，每帧每卡 32 个 AIC × 8 个专家。无原始张量。
- 验证器先核对摘要、借算与剩余 tile 归属，再按 rank、AIC、专家、逻辑 K、输出块次序和同核借算签名配对。对照帧若仍有交叠，整卡该帧剔除。用同核交叠前的匹配工作校正漂移，以校正后的超额时间之和除以实际交叠时长之和。
- [estimates.csv](estimates.csv) 同时记录两个时移对照的斜率、错位负对照和按轮与 rank 交叉重采样的区间。默认自适应模式 0 未记录实际分段，不当作纯双段样本。
- 时间窗口按软件标记定义，包含等待。损失不能解释为物理 HBM 损失，也不适用于副本归主或其他形状。单卡拆因实验见 [contentionbench](../../../experiments/megamoe/tests/contentionbench/README.md)。
