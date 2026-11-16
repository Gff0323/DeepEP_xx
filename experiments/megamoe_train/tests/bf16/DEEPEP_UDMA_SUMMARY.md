# DeepEP UDMA MoE 对比结果汇总

配置：EP8，每卡 M=4096，卡 0–7，NPU Event 计时（warmup 5 + 采样 10，rank0 中位数）。
每 rank `num_alloc_retries = 0`、`num_ooms = 0`，三族均未触发显存回收。
**所有数字均为 `--skip precision`，数值精度未验证。**

## 一、三族 × 三后端（complete = 前向+反向，ms）

| shape | H / F / TopK / 专家每卡 | MegaMoE | FSDP all2all | MC2 最快 | MegaMoE 加速比（vs all2all / vs MC2） |
| --- | --- | ---: | ---: | ---: | --- |
| flash | 5120 / 2304 / 6 / 4 | **14.54** | 19.31 | 19.05 | **1.33× / 1.31×** |
| pro | 7168 / 3072 / 6 / 4 | **25.91** | 32.33 | 33.17 | **1.25× / 1.28×** |
| glm | 6144 / 2048 / 8 / 8 | **20.73** | 27.78 | 25.99 | **1.34× / 1.25×** |

## 二、分前向 / 反向（ms）

| shape | 口径 | MegaMoE | all2all | MC2 最快 | vs all2all | vs MC2 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| flash | forward | 5.18 | 7.57 | 6.14 | 1.46× | 1.19× |
| flash | backward | 9.44 | 11.89 | 12.87 | 1.26× | 1.36× |
| pro | forward | 9.01 | 12.03 | 11.16 | 1.33× | 1.24× |
| pro | backward | 16.95 | 20.40 | 22.02 | 1.20× | 1.30× |
| glm | forward | 7.35 | 10.66 | 8.84 | 1.45× | 1.20× |
| glm | backward | 13.59 | 17.21 | 17.21 | 1.27× | 1.27× |

前向优势最大（1.33–1.46×），因为 MegaMoE 把 dispatch 融进 GMM1、combine 融进 GMM2；
反向收窄到 1.20–1.36×，因为反向是纯 GEMM 主导（`dw` 已达约 400 TFLOPS，接近峰值）。

## 三、MC2 的三档优化（complete，ms）

| shape | 全计入 | +plan 预计算 | +BF16 逐元素（fast） | 提速 |
| --- | ---: | ---: | ---: | ---: |
| flash | 24.82 | — | **19.05** | −23.2% |
| pro | 40.37 | 37.22 | **33.17** | −17.8% |
| glm | 32.57 | — | **25.99** | −20.2% |

优化手段：路由表与转置权重移到循环外、BF16 SwiGLU、BF16 归约（省掉 704 MB FP32 临时量）、缓冲复用。

## 四、参考配置单点（balanced / BF16 p / clip=0，pro shape）

| 项 | 参考实现（对方） | 本实现（fast） |
| --- | ---: | ---: |
| forward | 10.17 ms | 10.861 ms |
| backward | 未测 | 20.454 ms |
| complete | 未测 | 31.243 ms |

同配置同口径（plan 预算），差 6.8%，来自 p 的乘入位置（对方乘在 GMM2 输入侧，本实现乘在输出侧）与输入 gather 方式。

## 五、显存（pro shape，complete scope）

| 后端 | allocator 峰值 allocated / reserved | allocator 之外的窗口 | 合计估算 |
| --- | --- | ---: | ---: |
| MegaMoE | 3.28 / 3.63 GiB | SHMEM 674 MiB | **3.95 GiB** |
| FSDP all2all | 3.17 / 4.29 GiB | 无（HCCL 内部，不可见） | 3.17 GiB |
| MC2 fast | 4.65 / 5.50 GiB | UDMA heap 1.31 GiB | 5.93 GiB |

三家每层保存的激活基本一致（dispatch 后的 x + gate_up），差别是本实现多保留了 GMM2 输出
`out`（约 481 MiB/层，用于 `dp = <dy, out>`），以及 MC2 多一块 UDMA heap。

## 六、结论

1. **MegaMoE 三族一致最快**：complete 比 all2all 快 25–34%，比优化后的 MC2 快 25–31%。
2. **MC2 优化后追平 all2all**：flash/glm 反超，pro 差 2.6%。
3. **MC2 追不上 MegaMoE 的原因可测**：它需要两次独立集合通信，而 MegaMoE 把通信融进 GEMM kernel；
   MC2 的 GEMM+通信已占其前向约 90%（pro: 10.02/11.16 ms），逐元素再优化只有约 1 ms 空间。
4. 前向优势 > 反向优势，说明融合收益主要来自通信与 GEMM 的重叠。

## 七、原始数据位置

```text
主机 177.5.24.1  容器 gff-megamoe-train-atk-20261104
/mnt/share/g00897531/deepep-udma-20261116/
  runs/{flash,pro,glm}_ref/       MegaMoE + FSDP all2all（同进程，一次两组）
  runs/{flash,pro,glm}_deepep/    MC2 全计入
  runs/{flash,pro,glm}_fast/      MC2 fast
  runs/pro_balanced_fast/         参考配置单点
  logs/                           全部运行日志与分段计时
```
