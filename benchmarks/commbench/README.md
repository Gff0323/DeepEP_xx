# MegaMoE 通信 Benchmark

独立测试 SHMEM UDMA 在不同 EP、目的地址、提交粒度和数据到达节奏下的表现。沿用 `train-w8a8@e4f796c0` 的前向分组、peer 顺序和队列映射。参考 [PR #50 的分阶段提交和分组排空](https://github.com/sixer567/DeepGEMM-Ascend-public/blob/6323e9b8e462d91be91b9b3bb448982330056821/tests/comm_scenarios/cases.py#L251-L289)。在 DeepEP 仓库根目录执行命令。探针随源码分发，独立编译，不进入训练 wheel。

**当前状态**　CPU 路由和 C++ 主机模拟已通过。尚未编译 Ascend 版本或测量新探针。CPU 输出只包含计划量。文末的 GB/s 来自旧探针。

## 本地先看计划

Python 3.11+、NumPy。无须 torch 或 CANN。带 `--out` 时生成新文件，目标文件已存在会退出。

```powershell
py -3 -B -m unittest benchmarks.commbench.test_commbench -v
py -3 -B -m benchmarks.commbench matrix --tokens 4096 --stages dispatch,combine,x,dy,dx
py -3 -B -m benchmarks.commbench matrix --tokens 8192 --routing random --stages dispatch
py -3 -B -m benchmarks.commbench plan --model p2small --ep 32 --sweep window --out window.json
py -3 -B -m benchmarks.commbench plan --model p1 --ep 128 --stages x,dy,dx --rank 127
```

`matrix` 快速检查两种模型、四种 EP 的 rank 0。单配置用 `plan`，默认逐 rank 遍历，指定 `--rank` 可缩小范围。完整文件保存每卡、每阶段及每个 peer 和 AIV 的软件请求量。CPU 计算量随 EP、路由量和候选数增长。

| 模型 | H / F / TopK | 总路由专家 | EP16 | EP32 | EP64 | EP128 | 默认前向组数 |
|---|---|---:|---:|---:|---:|---:|---:|
| p1 | 7168 / 2304 / 6 | 384 | 24 | 12 | 6 | 3 | 4 |
| p2small | 3584 / 1792 / 8 | 256 | 16 | 8 | 4 | 2 | 6 |

每机连续 8 rank，M 为 4096 或 8192。表内 EP 列为每卡路由专家数。每卡本地共享专家不产生这些跨机请求。回放排除同机行，保留它们在源序列、目标地址和分核中的位置。

| 阶段 | 方向 | P1 每行 B | P2 Small 每行 B | 默认每次提交 WQE 上限 |
|---|---|---:|---:|---:|
| dispatch | 前向 X GET | 7424 | 3744 | 6 |
| combine | 前向 Y PUT | 14336 | 7168 | 4 |
| x | 反向 X 重传 GET | 7168 + 224 | 3584 + 112 | 32 |
| dy | 反向 dY GET | 7168 + 224 | 3584 + 112 | 32 |
| dx | 反向 dX PUT | 14336 | 7168 | 8 |

反向 x、dy 每行两笔 WQE，数据和 Scale 平面分别寻址。反向按专家、来源和 256 行块分配，作为通信量与压力对照。尚未模拟反向逐轮 dHp 分核、X 预取、dP 分担及 dX 物理队列淘汰策略。前向首波完整推进，后续假设 Combine 仍有积压。与真实训练遇到追平后恢复整波推进的执行次数可能有差别。

## 如何分辨窗口和调度收益

- `--submit` 控制每批 WQE 数，上限 32。x、dy 选择偶数。同一批不跨 peer、QP、阶段，余量会提交。
- `--window` 控制每个 peer 在一次完成确认前的行数，GET 段末会提前 quiet。PUT 默认每 Wave 按访问过的 peer 收尾。窗口设成正数可以增加中间确认。
- `--turn` 控制前向 Dispatch 每个 AIV 一次推进的行数。首波保持完整，默认 24。只提高窗口时，短 turn 仍然会截断请求。
- `--groups` 控制每波的 M256 容量。可用 `--head 4 --groups 8 --tail 4` 改首尾。中间如果有余量会多出一波。使用 `--sweep edges` 固定通信参数，比较当前分组和三种首尾组合。
- `--sweep window` 固定 Wave，交叉验证 24 与 48，再试 64。`--sweep wave` 联合改变分组和窗口到 4/32、6/48、8/64、12/96。若要隔离分组影响，应分别指定 `--groups`，保持 `--turn` 和 `--window` 一致。
- `--sweep submit` 扫描 2、4、6、8、12、16、24、32。`--reverse` 在同一次建链中补反序，独立启动的结果另存。

## 路由、节奏和并发

```powershell
py -3 -B -m benchmarks.commbench plan --ep 64 --model p1 --stages dispatch --routing rank_hot --rank 0
py -3 -B -m benchmarks.commbench plan --ep 32 --stages combine --gap-us 10 --sweep edges --rank 0
py -3 -B -m benchmarks.commbench plan --ep 32 --stages combine --timing timing.json --arm A
py -3 -B -m benchmarks.commbench plan --ep 32 --routing trace --routes topk.npy --stages dispatch,combine
```

- `balanced` 用 `(token*K+slot)%E`，`fixed` 用 `(token+slot)%E`。合成 random 采用 NumPy 无重复抽样，默认种子 20260825。三种热点模式 `expert_hot`、`rank_hot`、`node_hot` 各有 25% 概率把第一个槽放入目标 0 对应范围。热点结果是通信压力测试，未应用框架容量裁剪。
- 精确路由输入为整数 NPY，形状 `[EP,M,TopK]`，值为全局 expert ID。按原始 token 和 slot 顺序保存，禁止重复和越界。单独的专家计数或种子无法还原任意一次随机训练的地址顺序。
- `--gap-us` 从第一个 M-group 开始按绝对间隔释放已生产数据。历史 `timing.json` 的 `combine_start` 是各 rank 每波首个 Combine 调用，标为 `wave_combine_start_proxy`。它包含原策略的等待。不能用它证明调度改变后计算会等幅提前。
- 逐组精确回放使用相同的 `per_rank[arm][rank]` 结构，在每个 Wave 里给出长度等于 groups 的 `ready_us` 数组，起点为该 rank 的内核开始。必须提供与本次路由相同的顶层 `route_sha256`，即 C 连续小端 uint16 ID 字节的 SHA-256。匹配 EP、M、H、F、K、本地专家数、Wave 行数和分组，有 `layout_sha256` 时额外核对每波专家切片。历史无路由哈希的均衡数据只能用于近似回放。
- 多段同测时每个 AIV 交替提交各段的命令，使用独立缓冲区和相同的物理 QP 映射。一个 quiet 可能同时完成其他阶段的请求。计数是软件提交与等待的上限描述，实际 SQ 别名和门铃次数需要专门采样。尚未接入 FSDP、MoonEP 或真实 Cube 反馈。

## 拓扑和连续地址基准

```powershell
py -3 -B -m benchmarks.commbench plan --ep 16 --raw-bytes 3744 --rows 8192 --sweep plane
py -3 -B -m benchmarks.commbench plan --ep 128 --raw-bytes 7168 --pack 2 --stages combine --sweep hop --rank 0
```

`--raw-bytes` 开启连续地址基准，每卡访问偏移 hop 台机器上的同卡号 peer。把源和目标放到相隔 8 台的对应节点可用 `--ep 128 --hop 8`，实际柜间关系由节点顺序确定。`--sweep hop` 覆盖所有非零节点偏移。`--pack` 为一笔连续搬运的行数，单笔不超过 64 KiB；此时 window 的单位是合并后的请求。不能将此吞吐当成真实离散地址的吞吐。

`--sweep plane` 依次选双平面、仅六口、仅两口，物理建链固定 24:8，使用对应 QP 的 32、24、8 个 owner 分担同一批行。这个对照同时改变活跃 AIV 数。重建 32:0 需另做对照。EP16 沿用原始 owner，EP32 及以上按训练版的 `TrainingUdmaQueueForOwner` 规则轮转。低位和高位 peer 均使用显式编号，无 32/64 位位图截断。

## 设备入口

仅在已有训练环境和分配到的机器上运行。沿用训练 wheel、配套 SHMEM SDK、CANN 和原有日志配置。指定新的构建目录，脚本不安装 wheel。每次测试使用独立 SHMEM 端点和新的 JSON 输出。先检查 SHMEM SDK 和训练包中 libshmem.so 的 SHA-256 一致。

```bash
bash benchmarks/commbench/build.sh "$SHMEM_SDK" "$BUILD_DIR"
export SHMEM_UDMA_CONNECT_TIMEOUT_MS=3600000
# P1_PACKAGE 为 wheel 解包根目录，SHMEM_LOG_PATH 应开启 UDMA route selected 日志。
# DEEPEP_SHMEM_ENDPOINT 与 torchrun 的 master_port 使用不同端口。
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m benchmarks.commbench run --ep 16 --model p2small --stages dispatch \
  --lib "$BUILD_DIR/libcommbench.so" --out "$RUN_DIR/ep16-window.json" \
  --sweep window --reverse --warmup 3 --loops 23
```

训练包要能导入 `deep_ep` 和 `deep_ep_experimental.megamoe`。默认每微秒 1000 周期，paced 测试应按目标设备的 Timer 标定值设置 `--cycles-per-us`。所有进程要能读取相同代码和输入文件。运行入口不执行 SSH、设备抢占、清理或环境安装。

各 rank 同流 barrier 后记录 ACL Event，计入描述符读取、WQE、提交、最终 quiet 及主动等待。paced 吞吐含起始空档和生产间隔。每轮先取最慢卡，再给 P50 和最近秩 P95。带宽按所有 rank 的跨机请求总字节除以 EP 和 P50，GET 的重复读取按实际请求计数。混合阶段的 GB/s 是请求合计。每次校验收到的字节及同机保留区，再更换载荷并清空接收区单轮复验。整核 MFU 和梯度逐 bit 另用训练入口验收。

## 结果导入与验证

```powershell
py -3 -B -m benchmarks.commbench.evidence report.json --out samples.json
```

读取新报告或带 SHA-256 的旧 EP32 报告，复算逐轮最大值、慢 rank、P50/P95 和有效带宽。仅在同一份报告内合并完全相同的重复配置。保存原始轮次和各次启动摘要供求解器使用，不自动改写任何校准系数。CPU 计划、缺 rank、校验失败和被隔离的计时报告不能作为样本。

本地回归参考值来自 2026-12-14 P2 Small EP32、M4096 均衡。原始训练顺序探针每卡 GET 92,012,544 B，PUT 176,160,768 B。20 组正反序测量归到 10 个配置。GET 每 6 笔提交，窗口和推进量同时从 24 增到 48，带宽从 149.95 提高到 162.95 GB/s（两次 GB/s 的中位数）。新代码只复算历史报告。

| Wave 组数 | turn | window | CPU 计划的每卡 GET quiet 次数 |
|---:|---:|---:|---:|
| 6 | 24 | 24 | 1195 |
| 6 | 24 | 48 | 1171 |
| 6 | 48 | 24 | 1152 |
| 6 | 48 | 48 | 690 |
| 8 | 64 | 64 | 384 |
| 12 | 96 | 96 | 427 |

主机单元测试在临时目录编译与设备共用的 C++ 请求循环，用记录器核对实际发出的源、目标、peer、QP、字节数、提交和收尾。它无法验证 Ascend 编译兼容性、硬件完成顺序或性能。
