# NeuroBEM with PyKAN

This self-contained project replaces the TensorFlow residual NN with a PyKAN
Kolmogorov-Arnold Network. It preserves NeuroBEM's feature order, history window,
normalization, six residual outputs, and BEM + residual prediction convention.

Run commands from `/root/neurobem/Python` in the `kan_uav` environment:

```bash
CUDA_VISIBLE_DEVICES=1 conda run --no-capture-output -n kan_uav \
  python -m pykan_neurobem.train --settings_file pykan_neurobem/config.yaml

conda run --no-capture-output -n kan_uav \
  python -m pykan_neurobem.evaluate --run_dir /root/autodl-tmp/neurobem/pykan_runs/TIMESTAMP

conda run --no-capture-output -n kan_uav \
  python -m pykan_neurobem.predict --run_dir /root/autodl-tmp/neurobem/pykan_runs/TIMESTAMP \
  --data_root /root/autodl-tmp/neurobem/training_data/bem/test \
  --output_dir /root/autodl-tmp/neurobem/pykan_predictions/TIMESTAMP
```

PyKAN is much more expensive than an MLP at 200 input dimensions. Start with the
configured sample limits and small grid. Set either sample limit to `null` for the
complete split. `best_model.pt` contains model weights, configuration, step, and
metrics; `normalization.json` is required for evaluation and deployment.

`training.epochs` has conventional epoch semantics: every shuffled training
window is consumed exactly once per epoch. Validation runs after every epoch,
the best-validation checkpoint is kept, and periodic resumable checkpoints are
written every five epochs. After training, the best checkpoint is evaluated on
the untouched test split and 12 NeuroBEM-compatible residual/total plots, their
CSVs, a six-axis overview, metrics JSON, and training history are generated
automatically under the run directory. The default configuration uses the full
official flight-disjoint split with no sample caps.

To resume, set `training.resume` to an existing `best_model.pt`. The input shape
accepted by `NeuroBEMKAN.forward` is `[batch, history_len, feature_dim]`, and its
output is `[batch, 1, 6]`, matching the legacy model.

## TCN + 共享双头 KAN 训练

`NeuroBEM_PyKAN_完整流程.py` 的默认模型为：

```text
20×10 输入
  → TCN (10→32→10，残差连接，保持 20×10)
  → 展平 200
  → 共享 KAN 200→128
  → Force KAN 128→64→3
  → Torque KAN 128→64→3
```

训练默认最多 50 epoch、batch size 1024，使用 Adam 和
`CosineAnnealingWarmRestarts(T_0=10, T_mult=2, eta_min=1e-5)`。调度器在每个
batch 后更新学习率。Validation loss 连续 8 epoch 没有至少 `1e-4`
的改善时会 early stop，最后始终加载 validation 最佳 checkpoint 测试。

```bash
cd /root/neurobem/Python
conda run --no-capture-output -n kan_uav \
  python pykan_neurobem/NeuroBEM_PyKAN_完整流程.py
```

可以通过 `--epochs`、`--batch_size`、`--early_stop_patience` 修改上述参数。
`--early_stop_patience 0` 可关闭 early stopping。新 checkpoint 会记录
`architecture: TCN共享双头`。精简后的展示脚本只读取这一种新 checkpoint。

## 批量对比每个 test flight

`批量展示NN和KAN测试Flights.py` 只加载已训练模型并画图，不会重新训练。
它会先确认 NN 和 KAN 的 test 目录、flight-disjoint manifest 和归一化参数
相同，然后为官方 `testset.txt` 中的 13 个 testcase 各建一个 flight 目录：

```bash
cd /root/neurobem/Python
conda run --no-capture-output -n kan_uav \
  python pykan_neurobem/批量展示NN和KAN测试Flights.py
```

每个 testcase 内包含 `NN/`、`KAN/`、`NN_vs_KAN/` 三类图像和 `metrics.json`。
默认产物保存在数据盘 `/root/autodl-tmp/neurobem/nn_kan_test_flights/TIMESTAMP`。
使用 `--all_segments` 可画完整 test split 的 31 个 segment，使用 `--save_csv`
可额外保存逐点预测。
