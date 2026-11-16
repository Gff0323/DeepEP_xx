# DeepEP UDMA MoE 对比后端

在现有 `test_mega_moe.py` 入口里新增一个可选后端 `deepep_udma`，用 DeepEP 的
`ep_gmm_fused` UDMA 算子拼出**完整前向 + 前向反向**，与 MegaMoE 融合算子、FSDPTurbo
all2all 两条链路做同尺对比。

- 新增文件：`deepep_baseline.py`（唯一实现文件）
- 入口改动：`test_mega_moe.py` 中 7 处小分支，不新增测试入口、不重构原逻辑
- 计时 / 显存 / retry·OOM / rank 报告全部复用原有机制

## 一、接的两个算子

```python
alltoallv_gmm(x, W, local, received, received_rows=, output_all_to_allv=True)
    # 按 route 表把 x 分发到目的 rank 的专家 → 用目的端权重做 GMM → 返回接收矩阵
    # export=True 时第二返回值是接收序的输入副本（供 dW 使用）

gmm_alltoallv(x, W, local, received)
    # 对接收矩阵做本地逐专家 GMM → 结果按源 rank 送回，行序还原成发送时的顺序
```

要求：权重连续 `[local_experts, K, N]`（无 `trans_gmm_weight` 开关）；
`received[s*epr+le]` 为「源 rank s 发给我本地专家 le」的行数，布局为源 rank 主序。

## 二、补齐的四件事

| 缺口 | 做法 |
| --- | --- |
| 路由表 | `local[e]`（我发往全局专家 e 的行数）+ 一次 `all_gather` 得到 `received` |
| 权重布局 | 前向传 `W1ᵀ=[le,H,2F]`、`W2ᵀ=[le,F,H]`；反向正好用原始 `w2`、`w1`，无需转置 |
| autograd | `DeepEpMoE(torch.autograd.Function)`，前向保存 `x_received/act/hp/out/p` |
| 生命周期 | UDMA 与 MegaMoE 共用单进程 owner：`op.close()` → `init_udma_group` → 跑 → `destroy_udma_group`，全 rank 同序 |

## 三、数学链路（标准 MoE：p 乘在专家输出）

```text
前向   order = argsort(ids)                 行按全局专家分组
       x_sorted   = x[token_of_row]
       act, x_recv = alltoallv_gmm(x_sorted, W1ᵀ)      分发 + GMM1
       h  = silu(clamp(gate)) * clamp(up)              FP32
       hp = h → BF16                                   唯一一次舍入
       out = gmm_alltoallv(hp, W2ᵀ)                    GMM2 + 回送
       y  = Σ_k p_k · out_k                            单次 BF16 输出

后向   d_sorted = p·dy                                权重折进梯度
       dH, dy_w = alltoallv_gmm(d_sorted, W2)          GMM2 输入梯度
       dAct = SwiGLU/clip 导数(dH)
       dX   = gmm_alltoallv(dAct, W1)                  GMM1 输入梯度
       dW1 = dActᵀ·x_recv，dW2 = dy_wᵀ·hp              逐专家普通 GMM
       dp  = <dy, out>                                 发送序，无需额外索引
```

## 四、三种测量口径

| 口径 | 开启方式 | 计时窗口内包含 |
| --- | --- | --- |
| **全计入**（默认） | 无 | 路由表构建 + `W1ᵀ/W2ᵀ` 转置 + 两次集合通信 + 逐元素 + 归并 |
| **plan** | `DEEPEP_UDMA_PLAN=1` | 路由表与转置权重在循环外算一次；窗口内只剩算子链 |
| **fast** | `DEEPEP_UDMA_PLAN=1 DEEPEP_UDMA_FAST=1` | 在 plan 基础上：BF16 SwiGLU、BF16 归约、预分配复用 |

`fast` 放弃了与参考实现一致的 FP32 舍入点，**只用于求性能上界**，不可作为正确性结论。

辅助开关：`DEEPEP_UDMA_BREAKDOWN=1` 打印前向/反向分段计时（Event，默认零开销）。

## 五、使用方法

```bash
# 三族 shape、EP8、只测性能
python experiments/megamoe_train/tests/bf16/test_mega_moe.py 0,1,2,3,4,5,6,7 \
  --baseline-impl deepep_udma \
  --seq 4096 --hidden 7168 --ffn 3072 --topk 6 --expert-per-rank 4 \
  --routing-mode fsdp_fixed --topk-weight-dtype fp32 --swiglu-limit 10.0 \
  --save-gmm1-output bf16 --skip precision --warmup 5 --loops 10 \
  --shmem-ip-port tcp://127.0.0.1:29871 --output /path/to/new_dir

# 复用 EP8 profiling 配置（M8192/H5120/F2304/48 专家）
--deepep-profile

# 无设备自检
python test_mega_moe.py --deepep-profile --describe
```

前置条件：

```bash
DEEPEP_BUILD_MEGAMOE_TRAIN=ON DEEPEP_BUILD_EP_GMM_FUSED=ON  # 同一 wheel 含两个 native
python scripts/prepare_ep_gmm_fused_dependencies.sh          # 固定 catccos + 自建 SHMEM SDK
```

`--describe` 会打印 `udma_heap_bytes` 与各 rank 的 `received_rows_per_rank`。

## 六、支持范围与拒绝项

支持：BF16 激活、TP=1、`save=bf16`、FP32/BF16 topk 权重、现有 clip。
明确拒绝（不静默回退）：`save=none/mxfp8`、非 BF16 激活、世界大小超出 2..8、非 HCCL 后端。

## 七、已知限制

1. **数值未验证**：文中所有性能数字均来自 `--skip precision`；该后端的精度尚未在设备上确认。
2. **单 owner**：MegaMoE 与 UDMA 不能同进程常驻，因此三组对比必须分进程跑（本实现会在 UDMA 初始化前集合释放 MegaMoE 窗口，并把 baseline 标记为 `SKIPPED`）。
3. **显存口径**：报告里的 `allocated/reserved` 只是 torch allocator 峰值，MegaMoE 的 SHMEM 窗口与 UDMA heap 在 allocator 之外，横向比较时必须各自补上。
4. **权重重排**：前向的 `W1ᵀ/W2ᵀ` 连续化拷贝属于计时窗口（遵循"不缓存会变化的训练权重"的约定），`plan`/`fast` 口径才会把它移出窗口。

## 八、结果汇总

见同目录 `DEEPEP_UDMA_SUMMARY.md`。
