# MXFP8 FlexBal 单层训练接口

固定规格调试使用 `DEEPEP_MEGAMOE_BUILD_MODE=flexbal_dev bash experiments/megamoe/scripts/build.sh`。
这是旧 refactor 分支的专用构建。需要 FP32 梯度、FP32 路由权重、非零 clamp 或框架回调时，
用 `flexbal_train` 或 `w8a8_train` 构建，沿用 [SymmBuffer 整网接口](w8a8-training-framework-integration.md)。
不指定构建模式时脚本默认 `full`。构建脚本默认开启 UDMA，直接打包时需设置
`DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_UDMA=ON`。

## 从 SymmBuffer 迁移

```python
from deep_ep_experimental.megamoe import FlexBalTrain

layer = FlexBalTrain(group, max_recv_tokens=78080)
try:
    layer.prepare(x, w1, w2, sw1, sw2)
    y = layer(x, topk_idx, topk_weights)
    y.backward(dy)
finally:
    layer.close()
```

- `group` 是已初始化的 ProcessGroup 或 StoreGroup。各 rank 按同一顺序准备、前向、反向和释放。
  `78080` 是 P50 工作者使用的接收容量。其他路由需按实际每卡执行行数上界设置容量。
- `x` 为 BF16 `[4096,H]`。全局 256 个路由专家，令 `L=256/EP`。路由权重为 BF16
  `[L,2F,H]`、`[L,H,F]`，共享权重为 BF16 `[1,2F,H]`、`[1,H,F]`，均为连续张量。
  允许的 `(H,F)` 为 `(3584,1792)` 和 `(7168,2560)`。路由 ID 是 INT32 `[4096,8]`，
  路由概率是同形 BF16。至少一个训练输入需要梯度。
- `prepare` 根据激活和权重形状分配对称窗口，注册 2D MXFP8 权重并保留两个方向的快照。
  同一权重版本下多次前向可以共用一个快照。旧版本全部反向完成后再更新参数，各 rank 一起重新调用
  `prepare`。接口检查 PyTorch 版本号，绕过版本号的写入也必须手动刷新。更换模型维度前先 `close()`。
- 前向返回可微输出，也可传入 `out=`。默认通过 autograd 返回 BF16 权重梯度。
  传入 `weight_grad_out=(dw1,dw2,dsw1,dsw2)` 时按原顺序写入 BF16 缓冲区，
  autograd 不再返回这些权重梯度，调用者负责消费和复用顺序。
- 旧工作者仍可使用 `SymmBuffer`、`prepare_w8a8_weights(..., weight_quant="2d", shared_weights=(sw1,sw2))`
  和 `fp8_fp4_mega_moe`。生产模式固定比例设备规划、共享融合、原始输入重发、零裁剪、
  路由 MXFP8 与共享 BF16 Gate/Up 保存。五个通信阶段均使用 UDMA，反向副本 W1 转置读取保留内部 MTE。
- EP32 200B 的共享专家在反向主核启动前准备 `dY` 特征轴、`X.T` 和 `dY.T` 的 MXFP8
  数据与尺度。三次量化都计入完整反向 Event。路由专家保持自己的 `dY` 量化路径。
- CPU 接口和传输策略检查覆盖 EP2、4、8、16、32、64、128。设备正确性及性能需逐配置验收。
  EP2 和 EP4 保持主专家与副本槽等量，使用 128 位归并掩码。主专家每 32 个一批复用归并队列，
  关闭跨队列协助。EP2 的单卡物理接收上限是 65536 行，前后向采用同一上限。
