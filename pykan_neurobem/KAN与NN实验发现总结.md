# NeuroBEM 中 KAN 与 NN 实验发现总结

## 1. 实验目标

原 NeuroBEM 使用神经网络预测 BEM 没有建模的六维残差：

```text
[residual Fx, residual Fy, residual Fz,
 residual Tx, residual Ty, residual Tz]
```

本实验的目标是用 PyKAN 替换原 NN，并保持数据、归一化、损失权重和测试划分一致，判断 KAN 是否能更好地拟合无人机气动残差。

## 2. 共同数据与评价设置

### 2.1 输入与输出

- 历史窗口：20 帧。
- 每帧输入：10 维，包括角速度 3 维、线速度 3 维和电机转速 4 维。
- 模型输入形状：`[batch, 20, 10]`。
- 模型输出：六维 force/torque residual。
- 最终物理量：`BEM prediction + learned residual`。
- 输入和标签均只用训练集统计量归一化。

### 2.2 划分

正式 NN 和 KAN 都使用同一个 flight-disjoint split：

| Split | Flights | Segments |
|---|---:|---:|
| Train | 63 | 175 |
| Validation | 19 | 41 |
| Test | 13 | 31 |

完整划分记录在 `/root/autodl-tmp/neurobem/full_split/split_manifest.json`。Train、validation 和 test 之间没有 flight 重叠。

定量比较使用两种口径：

1. 完整 test split：31 个 segments，257,176 个窗口。
2. 官方 `testset.txt` 指定的13个 testcase segments，215,582 个窗口，用于逐 flight 画图和比较。

### 2.3 Fz 权重

原 NN 和所有 KAN 实验均使用：

```text
axis_weight_force  = [1, 1, 3]
axis_weight_torque = [1, 1, 1]
```

当前损失可写为：

```text
L = eFx² + eFy² + 3eFz² + eTx² + eTy² + eTz²
```

`Fz × 3` 只放大训练时 Fz 误差的梯度，不会把推理输出乘以 3。Fz 在物理单位下看起来更大，主要是因为它的训练集标准差约为 `1.491 N`，而 Fx 和 Fy 分别约为 `0.539 N` 和 `0.444 N`。

## 3. 模型演变

### 3.1 原 NeuroBEM NN

原 NN 是联合训练的双头 TCN，但 force 和 torque 从输入开始就使用独立参数：

```text
20×10 input
  ├── Force TCN → MLP → Fx, Fy, Fz
  └── Torque TCN → MLP → Tx, Ty, Tz
```

- 两个分支没有共享卷积或全连接参数。
- 两个 loss 相加后使用同一个 optimizer 联合训练。
- 可训练参数：27,814。

### 3.2 第一版：两个完全独立的 KAN

```text
flattened 200-D input
  ├── Force KAN:  200 → 128 → 64 → 3
  └── Torque KAN: 200 → 128 → 64 → 3
```

- 没有 TCN，直接把 20×10 历史窗口展平为 200 维。
- Force 和 torque 两个 KAN 完全不共享参数。
- 可训练参数：815,616，约为原 NN 的29倍。
- Batch size：4,096。
- 使用固定 `1e-3` 学习率。
- 完成60 epoch，validation 最佳为第19 epoch，后续出现过拟合。
- 对应运行：`/root/autodl-tmp/neurobem/pykan_python_runs/20260712-073110`。

### 3.3 当前版本：TCN + 共享双头 KAN

```text
[batch, 20, 10]
       ↓
TCN: 10 → 32 → 10
kernel size: 7, 5
same padding + residual connection
       ↓
flatten: 20×10 → 200
       ↓
shared KAN: 200 → 128
       ├── Force KAN:  128 → 64 → 3
       └── Torque KAN: 128 → 64 → 3
```

- TCN 先提取局部时间特征，同时保持 20×10 形状。
- Force 和 torque 共享 TCN 和 `200→128` KAN，仅 `128→64→3` 两个输出头独立。
- 可训练参数：512,298。
- Batch size：1,024。
- Optimizer：Adam，初始学习率 `1e-3`。
- Scheduler：`CosineAnnealingWarmRestarts(T_0=10, T_mult=2, eta_min=1e-5)`，每个 batch 更新。
- 最多50 epoch，early stopping patience 为8，`min_delta=1e-4`。
- 实际在第18 epoch 提前停止，最佳 checkpoint 为第10 epoch。
- 对应运行：`/root/autodl-tmp/neurobem/pykan_python_runs/20260714-084728`。

当前训练文件已精简为只保留这一种算法：[NeuroBEM_PyKAN_完整流程.py](./NeuroBEM_PyKAN_%E5%AE%8C%E6%95%B4%E6%B5%81%E7%A8%8B.py)。

## 4. 完整 test split 结果

31 个 test segments、257,176 个窗口：

| 模型 | Force RMSE [N] | Torque RMSE [Nm] |
|---|---:|---:|
| 原 NN | **0.291743** | **0.008181** |
| 第一版独立 KAN | 0.309161 | 0.010307 |
| 当前 TCN + 共享双头 KAN | **0.274752** | 0.008881 |

当前 KAN 相对第一版独立 KAN：

- Force RMSE 降低11.13%。
- Torque RMSE 降低13.83%。

当前 KAN 相对原 NN：

- Force RMSE 降低5.82%，已优于 NN。
- Torque RMSE 高8.56%，仍然略差于 NN。

### 4.1 完整 test 逐轴结果

| 模型 | Fx [N] | Fy [N] | Fz [N] | Tx [Nm] | Ty [Nm] | Tz [Nm] |
|---|---:|---:|---:|---:|---:|---:|
| 原 NN | 0.181007 | 0.153136 | 0.446237 | **0.009409** | **0.010341** | **0.002307** |
| 第一版独立 KAN | 0.195438 | 0.167092 | 0.469707 | 0.012507 | 0.012277 | 0.003396 |
| 当前 TCN + 共享双头 KAN | **0.179351** | **0.151591** | **0.413908** | 0.010968 | 0.010387 | 0.002905 |

## 5. 13个官方 testcase 结果

13 个官方 testcase segments、215,582 个窗口：

| 模型 | Force RMSE [N] | Torque RMSE [Nm] |
|---|---:|---:|
| 原 NN | 0.300825 | **0.008898** |
| 第一版独立 KAN | 0.329942 | 0.011227 |
| 当前 TCN + 共享双头 KAN | **0.293700** | 0.009656 |

### 5.1 当前 KAN 与 NN 逐轴结果

| 轴 | 当前 KAN | 原 NN |
|---|---:|---:|
| Fx [N] | **0.187238** | 0.190780 |
| Fy [N] | **0.163177** | 0.166258 |
| Fz [N] | **0.443953** | 0.455465 |
| Tx [Nm] | 0.011932 | **0.010234** |
| Ty [Nm] | 0.011295 | **0.011255** |
| Tz [Nm] | 0.003120 | **0.002475** |

所有13个 flight 的图和指标在：

- 当前 KAN vs NN：`/root/autodl-tmp/neurobem/nn_kan_test_flights/20260714-092434`
- 第一版独立 KAN vs NN：`/root/autodl-tmp/neurobem/nn_kan_test_flights/20260714-080201`

## 6. 主要发现

### 6.1 KAN 的问题不是参数太少

第一版独立 KAN 的参数约为原 NN 的29倍，但 force 和 torque 均差于 NN。结果表明，参数量大不代表对该问题的归纳偏置更合适。

### 6.2 显式建模时间结构非常重要

直接把 20×10 展平后交给 KAN，模型需要自己从200个位置中学习时间关系。加入 TCN 后，尽管参数量从815,616降至512,298，force 和 torque 均显著改善。

### 6.3 共享特征不是 torque 较差的唯一原因

原 NN 的 force/torque 分支完全独立，当前 KAN 则共享 TCN 和 `200→128` KAN。因此当前 KAN 中 `Fz × 3` 的梯度会影响共享特征，理论上存在 force/torque 负迁移的可能。

但第一版两个完全独立的 KAN，torque RMSE 仍为 `0.010307 Nm`；加入 TCN 并共享特征后反而改善到 `0.008881 Nm`。因此 torque 的主要难点更可能是小幅、噪声敏感时序信号的建模，而不是单纯的“是否共享”。

### 6.4 当前 KAN 的 force 已优于 NN，torque 仍有差距

这一趋势在完整31 segments 和官方13 testcase 两种统计口径下都成立。下一步的优化重点应该是 torque，而不是继续增大整体 KAN。

### 6.5 Fz 数值大不是因为预测时乘了3

Fz 权重只作用于 loss。在13个官方 testcase 上，当前 KAN 的 Fz RMSE 为 `0.443953 N`，原 NN 为 `0.455465 N`，因此总体上 KAN 的 Fz 并没有更差。

但 `2021-02-23-22-54-17_seg_1` 是明显例外：当前 KAN Fz RMSE 约为 `1.068 N`，NN 约为 `0.431 N`。这是逐 flight 的泛化异常，会使某些图上的 KAN z 轴看起来特别差。

### 6.6 不能把多个 flight 直接连在一张时间图上

早期 KAN 图像比 NN 图像更乱，主要是因为把31个 segments、13个 flights 和多次重置的局部时间轴强行画到同一张图上。当原 NN 和 KAN 都按单个连续 flight segment 画图时，图像都是连续可读的。

## 7. 当前仍不能直接下结论的问题

第一版独立 KAN 和当前 KAN 之间同时改变了：

- 是否使用 TCN。
- 是否共享特征。
- Batch size。
- 学习率 scheduler。
- Early stopping。
- 参数量和优化器更新次数。

因此，现有结果能证明“当前整体方案更好”，但不能单独证明改善全部来自 TCN 或共享结构。

## 8. 建议的下一步实验

### 8.1 严格比较共享与独立分支

保持数据、TCN、batch size、scheduler、early stopping 和参数量尽量一致，只改变分支方式：

```text
A: shared TCN + shared 200→128 + two 128→64→3 heads
B: independent Force/torque TCN + independent KAN heads
```

这才能严格判断共享特征对 torque 是促进还是干扰。

### 8.2 分开记录 force loss 和 torque loss

当前训练历史主要记录总 loss。建议同时保存：

- `train_force_loss`
- `train_torque_loss`
- `val_force_loss`
- `val_torque_loss`

这样可以判断 early stopping 是由 force 还是 torque 主导。

### 8.3 针对 torque 做小幅调整

在保留当前 force 性能的前提下，可依次测试：

1. 稍微增大整体 torque loss 权重。
2. 为 torque head 使用独立学习率。
3. 对 torque 使用 Huber loss，降低少量尖峰噪声的影响。
4. 优先检查 `2021-02-23-22-54-17` 等异常 flight，而不只看全局平均值。

## 9. 当前使用命令

训练当前 TCN + 共享双头 KAN：

```bash
cd /root/neurobem/Python
conda run --no-capture-output -n kan_uav \
  python pykan_neurobem/NeuroBEM_PyKAN_完整流程.py
```

用已训练的 NN 和当前 KAN 生成13个 flight 的对比图：

```bash
cd /root/neurobem/Python
conda run --no-capture-output -n kan_uav \
  python pykan_neurobem/批量展示NN和KAN测试Flights.py
```

## 10. 当前结论

1. KAN 并不是因为参数少而落后；第一版 KAN 参数远多于 NN，但性能更差。
2. 对 NeuroBEM 这类短时序气动残差问题，TCN 提供的时间归纳偏置非常重要。
3. 当前 TCN + 共享双头 KAN 已在 force 上稳定优于原 NN。
4. Torque 性能相比第一版 KAN 已明显改善，但仍略差于原 NN。
5. 下一步应优先做严格的共享/独立消融实验和 torque 专项优化，而不是盲目继续增加 KAN 参数。

