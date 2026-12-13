# MegaMoE + MoonEP 联合优化与 PR 复验（EP32，2026-12-13）

请从 [feature/megamoe-flexbal-w8a8](https://github.com/WanhaoZhang/DeepEP/tree/feature/megamoe-flexbal-w8a8) 新开个人实验分支，PR 也选这条分支。先看 **P90 ON 反向**，再用 balanced 和 P50 检查通用路径。提交时把基线和候选的完整 Event、前反向主核、精度和提交号一起给我，我会用相同输入独立复验。

## 从哪里开始

`experiment/w8a8-sync-20261213` 已从 `c31389c` 推进 13 个提交至 [6cbf520](https://github.com/WanhaoZhang/DeepEP/commit/6cbf520029e5b89ca2a09281178bb6ca3ca71b12)，包括 EP32 副本调度、UDMA GET、反向 dP/dX 和上游 train-w8a8 至 3a0a702 的改动。[9092db4](w8a8-ep32-on-20261213.md) 补了结果。后续以 feature 最新提交为准。旧的 p90、p90-r2 和 V1 锁定提交只用于回溯。

在 V2 解压目录下执行。需要 Python 3.12+、NumPy、Git 和 OpenSSH。包内 repo 的 origin 指向离线 bundle，所以单独添加 upstream。下面以有目标仓库写权限为例，使用 fork 时仅把推送地址改成自己的 fork。

```powershell
python -B restore.py
python -B verify.py
git -C repo remote add upstream git@github.com:WanhaoZhang/DeepEP.git
git -C repo fetch upstream feature/megamoe-flexbal-w8a8
git -C repo merge-base --is-ancestor 9092db4 FETCH_HEAD
if ($LASTEXITCODE) { throw "请核对目标分支" }
$base = git -C repo rev-parse FETCH_HEAD
$branch = "experiment/$env:USERNAME-moon-ep32"
git -C repo switch -c $branch $base
git -C repo status -sb
python -B verify.py
```

先记录 `$base` 并跑基线，再改 repo 下的实现。每次提交新文件，保持工作区干净。基线与候选分别构建，记录 commit、tree 和 wheel SHA256。若目标分支在开发期间前进，先同步，重新测受影响的组合。不要直接向 feature 或 main 推送实验代码。

## 优化目标和当前差距

单层训练算子，4 节点 × 8 卡，EP32。每卡 M4096，H3584，F1792，E256，Top8，每卡 8 个原生专家和 1 个同宽共享专家。MXFP8，权重 2D 量化，BF16 主权重、权重梯度和路由权重，SwiGLU limit 0、scale 1，五段 UDMA 全开，mask 31。偏载来自真实专家计数投影和合成 Top8，无法还原真实逐 token 共选、来源和整网 step。

[12 月 13 日短测](w8a8-ep32-on-20261213.md) 使用 6cbf520，每场景一次正式作业，均为 ON。下表时间单位为 ms。P50、P90 场景名表示负载分位，列中的 p50、p95 表示耗时分位。

| 场景 | 前向主核 p50 / MFU | 反向主核 p50 / MFU | 完整 Event F+B p50 / p95 |
|---|---:|---:|---:|
| balanced | 2.336 / 70.40% | 4.889 / 67.26% | 7.482 / 7.583 |
| p50 | 2.508 / 65.57% | 5.875 / 55.97% | 8.784 / 9.013 |
| p90 | 2.603 / 63.15% | 6.009 / 54.72% | 9.105 / 9.204 |

**长期目标为前、反向主核各达到 80% MFU。** 按每卡 864 TFLOP/s，前向有效算量 6×M×H×F×9，反向两倍，对应 2.055 和 4.110 ms。P90 距目标还需分别缩短约 0.548 和 1.899 ms。单个 PR 可以只解决其中一部分。

- **MoonEP 规划与通信**。从 [moonep_rank.cpp](../csrc/kernels/mega_moe/moonep_rank.cpp) 和 [placement](../csrc/kernels/mega_moe/common/moonep_placement.hpp) 入手。P90 执行峰值已降至 32927 行，均衡为 32768 行。建议比较碎片副本、跨机热点卡对、权重就绪等待及规划开销。只降低峰值行数不足以证明加速。
- **MegaMoE 反向**。从 [stage](../csrc/kernels/mega_moe/stage/) 跟踪副本计算、dW 归主、dX combine 和最慢卡尾部。P90 比 balanced 多约 1.12 ms 反向主核时间。通过单变量 A/B 和打点判断来源，不能直接把差值归给规划器。
- 并行开发时请在 PR 里注明改动路径。建议规划策略、算子流水分开提交，便于逐项复验。

## 如何跑

V1 和 V2 原包在项目内部交接目录，按随包 SHA256 校验。V1 有 28 个场景，固定 9231dc4，按包内 START_HERE.md 的 Linux 环境复现历史结果。V2 有 22 个场景、34 帧，带 6cbf520 离线源码。三组基础路由相同。**新 PR 建议用同一套 V2 脚本重跑基线和候选**。上表来自独立短测，V2 离线校验和无卡探针无法替代正式设备验证。

先按内部交接说明配置自己的 SSH、Share、依赖及镜像，协调机器时段。以下每行独立执行，确认前一作业退出后再跑下一条。示例节点顺序 1256，全部空闲且有使用权限时才能正式运行。

```powershell
python -B run.py list
python -B run.py status
python -B run.py p90-on --nodes 1256 --probe
python -B run.py p90-on --nodes 1256
python -B run.py balanced-on --nodes 1256
python -B run.py p50-on --nodes 1256
python -B analyze.py
```

| 需要回答的问题 | 同一版本补跑的场景 |
|---|---|
| 均衡能否抵消引入的开销 | p90-native、p90-fixed、p90-on。native 关闭 FlexBal，fixed 走固定归属的融合路径，on 允许重分配。native 与 fixed 的差异还包含融合路径变化 |
| 单专家热点是否放大尾部 | p90-on 与 peak90-on，保持逐卡总量 |
| 来源聚集时通信是否退化 | p90-on、random90-on、cluster90-on，保持全局专家计数和 Top8 行集合 |
| 动态切换能否正确复用状态 | early-on、late-on、shift-on，每组五帧轮换，每帧六次正式采样 |
| 改了触发阈值 | below-on、above-on、light-on，另看 h50-on、h90-on 留出样本 |

## 复验与收录

1. **先验正确性**。每帧预热前逐卡对同物理分配参考做 y、dx、dtopk_weights、dw1、dw2、shared_dw1、shared_dw2、counts 八项逐位比较。静态 256 项，五帧 1280 项。核对物理分配、接收计数与 CPU 计划，检查 dW 归主、非有限值和未拆分参考的相对 L2。拆分舍入可能改变跨模式哈希。修改放置策略时一并提供独立 CPU 参考、更新的期望分配和不变的输入路由，保留原基线校验。
2. **同条件对照**。固定节点顺序、路由、容量、精度、镜像、脚本和编译选项。三组默认容量依次为 32768、57088、78080。Timer 关闭，预热 5 次，采样 30 次。每轮取 32 卡最大值后算 p50/p95。主核 F+B 先在同卡同轮相加。完整 Event 读 event_ms.complete。两个独立分位数不能相加，Event 与主核也不能直接相减来定性某阶段开销。
3. **看重复性**。建议先筛一轮，有收益再交错跑至少三组 A/B。优先看 P90 ON 完整 Event F+B p50，报告 p95、各次结果和另外两组回归。节省比例为 (基线耗时 − 候选耗时) / 基线耗时。收益与波动接近时补测。单核变快但完整算子变慢、精度失败或尾延迟明显恶化时先定位。这里没有预设固定百分比的自动收录线。
4. **交付证据**。保留 results 下的 job.json、source_lock.json、checks.json、report.json、summary.json 和原始日志。analyze.py 比较同提交不同模式，跨提交需按相同场景和模式另做 A/B。Timer 仅用于诊断，保留各 rank 原始轨道，局部时钟未同步时不比较跨卡绝对时间。原始数据、机器标识和大文件留在内部目录。

```powershell
$head = git -C repo rev-parse HEAD
git -C repo status -sb
git -C repo push -u upstream $branch
```

PR 请写明基线和候选完整 SHA、改动假设、受影响路径、输入和构建指纹、每组重复次数与精度、完整 Event p50/p95、前反向主核时间和 MFU、已知退化及未测项。内部结果路径另发。收到后我会按 PR 实际提交重新构建和复验，再决定是否合入。
