"""
冻结原 C++ BEM Force 的 TCN + 双头 KAN 训练脚本。

模型结构：

    原始 20×10 状态窗口
          ├── 原 C++ BEM（按完整 segment 顺序计算并缓存）→ F_bem
          └── 归一化 → TCN展平(200) ─┐
                    最后一帧(10) ────┴→ concat(210) → 共享 KAN
                                  ├── Force head:  128→3 → ΔF
                                  └── Torque head: 128→3 → 完整 Torque

    y = [F_bem + ΔF, Torque]

为什么先缓存：原 C++ BEM 的 GSL 求根器会保留每个旋翼的区间状态，必须按
segment 原始顺序运行；而 KAN 训练需要随机打乱窗口。缓存把这两件事解耦，
但 BEM 仍然是 forward 中冻结的物理分支，不是 KAN 的输入。

默认第一次运行会调用原 simulator/build/bem-model 生成缓存，并核对它与数据
文件中已有的 BEM Force。之后重复训练直接读取缓存。Torque 完全不使用 BEM。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from kan import KAN
from tqdm import tqdm


# =============================================================================
# 1. 配置
# =============================================================================

数据根目录 = Path("/root/autodl-tmp/neurobem/full_split/bem")
原始处理数据目录 = Path("/root/autodl-tmp/neurobem/data/processed_data")
输出根目录 = Path("/root/autodl-tmp/neurobem/cpp_bem_kan_runs")
C加加BEM程序 = Path("/root/neurobem/simulator/build/bem-model")
BEM缓存目录 = Path("/root/autodl-tmp/neurobem/cache/cpp_bem_force")

随机种子 = 42
# 20帧时序经过TCN，同时把原始最后一帧作为skip connection直接送入KAN。
历史长度 = 20
比较对齐历史长度 = 20
正式训练轮数 = 50
正式批大小 = 1024
学习率 = 1e-3
最小学习率 = 1e-5
余弦首周期 = 10
余弦周期倍率 = 2
早停耐心 = 8
早停最小改善 = 1e-4

无人机质量 = 0.752
无人机惯量 = [0.00252, 0.00214, 0.00436]
轴权重列表 = [1.0, 1.0, 3.0, 1.0, 1.0, 1.0]

全部列名 = [
    "t", "ang acc x", "ang acc y", "ang acc z",
    "ang vel x", "ang vel y", "ang vel z",
    "quat x", "quat y", "quat z", "quat w",
    "acc x", "acc y", "acc z",
    "vel x", "vel y", "vel z",
    "pos x", "pos y", "pos z",
    "mot 1", "mot 2", "mot 3", "mot 4",
    "dmot 1", "dmot 2", "dmot 3", "dmot 4", "vbat",
    "model_fx", "model_fy", "model_fz",
    "model_tx", "model_ty", "model_tz",
    "residual_fx", "residual_fy", "residual_fz",
    "residual_tx", "residual_ty", "residual_tz",
]

输入列名 = [
    "ang vel x", "ang vel y", "ang vel z",
    "vel x", "vel y", "vel z",
    "mot 1", "mot 2", "mot 3", "mot 4",
]

观测列名 = [
    "ang acc x", "ang acc y", "ang acc z",
    "acc x", "acc y", "acc z",
]


# =============================================================================
# 2. 原 C++ BEM 顺序缓存
# =============================================================================

def 查找CSV(目录: Path) -> list[Path]:
    文件 = sorted(目录.rglob("bem_*.csv"))
    if not 文件:
        raise FileNotFoundError(f"在 {目录} 中没有找到 bem_*.csv")
    return 文件


def 读取CSV(文件: Path) -> pd.DataFrame:
    数据 = pd.read_csv(文件, names=全部列名, header=None)
    if 数据.shape[1] != len(全部列名):
        raise ValueError(f"{文件} 有 {数据.shape[1]} 列，预期 {len(全部列名)} 列")
    return 数据


def 缓存文件名(源文件: Path) -> Path:
    split = 源文件.parent.name
    return BEM缓存目录 / split / f"{源文件.stem}.npy"


def 对应原始C加加输入(训练文件: Path) -> Path:
    """41列 bem_*.csv 来自有表头的29列 merged_*.csv；原程序必须读取后者。"""
    if not 训练文件.name.startswith("bem_"):
        raise ValueError(f"无法映射原始 C++ 输入：{训练文件}")
    original = 原始处理数据目录 / ("merged_" + 训练文件.name[len("bem_"):])
    if not original.is_file():
        raise FileNotFoundError(f"找不到原始有表头 segment：{original}")
    return original


def 生成一个BEM缓存(源文件: Path, 强制重算: bool = False) -> dict:
    """调用原 bem-model；每个进程只处理一个完整 segment，保留求根器顺序。"""
    缓存文件 = 缓存文件名(源文件)
    缓存文件.parent.mkdir(parents=True, exist_ok=True)
    if 缓存文件.exists() and not 强制重算:
        force = np.load(缓存文件, mmap_mode="r")
        return {"file": str(源文件), "rows": int(len(force)), "cached": True}

    if not C加加BEM程序.is_file():
        raise FileNotFoundError(f"找不到原 C++ BEM：{C加加BEM程序}")

    临时输出 = 缓存文件.with_suffix(".cpp_output.csv")
    环境 = os.environ.copy()
    # bem-model 内部每帧只并行四个旋翼；多个 segment 同时运行时限制每进程线程数。
    环境.setdefault("OMP_NUM_THREADS", "4")
    原始输入 = 对应原始C加加输入(源文件)
    subprocess.run(
        [str(C加加BEM程序), str(原始输入), str(临时输出)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        env=环境,
    )

    # 原始输入是有表头的29列，C++在末尾追加 Force(3)+Torque(3)。
    cpp数据 = pd.read_csv(临时输出, header=None).to_numpy(np.float64)
    if cpp数据.ndim != 2 or cpp数据.shape[1] != 35:
        raise RuntimeError(f"{源文件.name} 的 C++ 输出形状异常：{cpp数据.shape}")
    cpp_force = cpp数据[:, 29:32]
    原数据 = 读取CSV(源文件)
    已存force = 原数据[["model_fx", "model_fy", "model_fz"]].to_numpy(np.float64)
    if cpp_force.shape != 已存force.shape:
        raise RuntimeError(f"{源文件.name} 的 C++ 输出行数不一致")

    max_abs = np.max(np.abs(cpp_force - 已存force), axis=0)
    # CSV writer 只保存有限有效数字，1e-6 是正常的文本舍入误差。
    if float(max_abs.max()) > 2e-5:
        raise RuntimeError(
            f"{源文件.name} 重新计算的 C++ Force 与原数据不一致：{max_abs.tolist()}"
        )

    np.save(缓存文件, cpp_force.astype(np.float32))
    临时输出.unlink(missing_ok=True)
    return {
        "file": str(源文件),
        "rows": int(len(cpp_force)),
        "cached": False,
        "max_abs_vs_stored": max_abs.tolist(),
    }


def 准备全部BEM缓存(
    文件列表: list[Path], workers: int, 强制重算: bool = False
) -> list[dict]:
    """不同 segment 可并行；每个 segment 内仍严格按时间顺序。"""
    BEM缓存目录.mkdir(parents=True, exist_ok=True)
    结果: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(生成一个BEM缓存, f, 强制重算): f for f in 文件列表
        }
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="原 C++ BEM 顺序缓存"
        ):
            结果.append(future.result())
    return 结果


# =============================================================================
# 3. 数据、标签和归一化
# =============================================================================

def 根据观测计算完整物理量(数据: pd.DataFrame) -> np.ndarray:
    """Force=m*a；Torque=I*omega_dot + omega×(I*omega)，不使用 BEM Torque。"""
    linear_acc = 数据[["acc x", "acc y", "acc z"]].to_numpy(np.float64)
    angular_acc = 数据[["ang acc x", "ang acc y", "ang acc z"]].to_numpy(np.float64)
    omega = 数据[["ang vel x", "ang vel y", "ang vel z"]].to_numpy(np.float64)
    inertia = np.asarray(无人机惯量, dtype=np.float64)
    force = 无人机质量 * linear_acc
    torque = inertia * angular_acc + np.cross(omega, inertia * omega)
    return np.concatenate([force, torque], axis=1)


class 运行统计:
    def __init__(self, dim: int):
        self.sum = np.zeros(dim, np.float64)
        self.square_sum = np.zeros(dim, np.float64)
        self.count = 0

    def 更新(self, x: np.ndarray) -> None:
        self.sum += x.sum(axis=0)
        self.square_sum += np.square(x).sum(axis=0)
        self.count += len(x)

    def 结果(self) -> tuple[np.ndarray, np.ndarray]:
        mean = self.sum / self.count
        std = np.sqrt(np.maximum(self.square_sum / self.count - mean**2, 1e-12))
        return mean, std


def 计算训练集统计(训练文件: list[Path]) -> dict:
    input_stats = 运行统计(len(输入列名))
    delta_force_stats, torque_stats = 运行统计(3), 运行统计(3)
    for 文件 in tqdm(训练文件, desc="训练集归一化统计"):
        data = 读取CSV(文件)
        raw_input = data[输入列名].to_numpy(np.float64)
        bem_force = np.load(缓存文件名(文件)).astype(np.float64)
        total_y = 根据观测计算完整物理量(data)
        input_stats.更新(raw_input)
        delta_force_stats.更新(total_y[:, :3] - bem_force)
        torque_stats.更新(total_y[:, 3:])

    input_mean, input_std = input_stats.结果()
    force_mean, force_std = delta_force_stats.结果()
    torque_mean, torque_std = torque_stats.结果()
    output_mean = np.concatenate([force_mean, torque_mean])
    output_scale = np.concatenate([force_std, torque_std])
    return {
        "input_mean": input_mean.tolist(),
        "input_std": input_std.tolist(),
        "head_output_mean": output_mean.tolist(),
        "head_output_scale": output_scale.tolist(),
        "loss_scale": output_scale.tolist(),
        "target": "[m*a, I*omega_dot + omega cross I*omega]",
        "force_definition": "exact frozen C++ BEM force + learned delta force",
        "torque_definition": "fully learned total torque; no BEM torque",
    }


def 制作历史窗口(
    文件列表: list[Path], 最多样本数: int | None = None, 保留时间: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray | None]:
    xs, ys, observations, bem_forces, times = [], [], [], [], []
    for 文件 in tqdm(文件列表, desc="制作历史窗口"):
        data = 读取CSV(文件)
        raw_input = data[输入列名].to_numpy(np.float32)
        total_y = 根据观测计算完整物理量(data).astype(np.float32)
        observation = data[观测列名].to_numpy(np.float32)
        bem_force = np.load(缓存文件名(文件)).astype(np.float32)
        end = np.arange(比较对齐历史长度 - 1, len(data))
        index = end[:, None] - np.arange(历史长度 - 1, -1, -1)[None, :]
        xs.append(raw_input[index])
        ys.append(total_y[end])
        observations.append(observation[end])
        bem_forces.append(bem_force[end])
        if 保留时间:
            times.append(data["t"].to_numpy(np.float32)[end])

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    obs = np.concatenate(observations)
    bem = np.concatenate(bem_forces)
    time = np.concatenate(times) if 保留时间 else None
    if 最多样本数 is not None and len(x) > 最多样本数:
        choice = np.random.default_rng(随机种子).choice(len(x), 最多样本数, replace=False)
        x, y, obs, bem = x[choice], y[choice], obs[choice], bem[choice]
        if time is not None:
            time = time[choice]
    return tuple(torch.from_numpy(a) for a in (x, y, obs, bem)) + (time,)


# =============================================================================
# 4. 冻结 BEM 分支和可训练 KAN
# =============================================================================

class 冻结C加加BEM力(torch.nn.Module):
    """forward 中的冻结物理分支；缓存值不参与梯度，也没有参数。"""
    def forward(self, cached_force: torch.Tensor) -> torch.Tensor:
        if cached_force.ndim != 2 or cached_force.shape[1] != 3:
            raise ValueError("cached_force 应为 [batch,3]")
        return cached_force.detach()


class 冻结BEM物理KAN(torch.nn.Module):
    def __init__(self, statistics: dict, device: str):
        super().__init__()
        input_dim = len(输入列名)
        self.bem_force = 冻结C加加BEM力()
        self.register_buffer("input_mean", torch.tensor(statistics["input_mean"], dtype=torch.float32))
        self.register_buffer("input_std", torch.tensor(statistics["input_std"], dtype=torch.float32))
        self.register_buffer("head_output_mean", torch.tensor(statistics["head_output_mean"], dtype=torch.float32))
        self.register_buffer("head_output_scale", torch.tensor(statistics["head_output_scale"], dtype=torch.float32))

        self.tcn = torch.nn.Sequential(
            torch.nn.Conv1d(input_dim, 32, kernel_size=7, padding=3),
            torch.nn.LeakyReLU(0.2),
            torch.nn.Conv1d(32, input_dim, kernel_size=5, padding=2),
        )
        self.tcn_activation = torch.nn.LeakyReLU(0.2)
        common = dict(grid=3, k=3, device=device, symbolic_enabled=False,
                      auto_save=False, save_act=False)
        self.shared_kan = KAN(
            width=[(历史长度 + 1) * input_dim, 128], seed=随机种子, **common
        )
        # 输出头只保留一层KAN：去掉原来的128→64隐藏层。
        self.force_head = KAN(width=[128, 3], seed=随机种子 + 1, **common)
        self.torque_head = KAN(width=[128, 3], seed=随机种子 + 2, **common)
        for name, parameter in self.named_parameters():
            if "symbolic_fun" in name:
                parameter.requires_grad_(False)

    def forward(self, x_physical: torch.Tensor, cached_bem_force: torch.Tensor) -> dict:
        bem_force = self.bem_force(cached_bem_force)
        normalized = (x_physical - self.input_mean) / self.input_std
        sequence = normalized.permute(0, 2, 1)
        feature = self.tcn(sequence) 
        flat = feature.permute(0, 2, 1).reshape(len(x_physical), -1)
        # 类似skip connection：KAN既看到TCN提取的整段时序特征，
        # 也直接看到未经TCN变换的归一化最后一帧。
        last_frame = normalized[:, -1, :]
        kan_input = torch.cat([flat, last_frame], dim=1)
        shared = self.shared_kan(kan_input)
        force_n = self.force_head(shared)
        torque_n = self.torque_head(shared)
        delta_force = force_n * self.head_output_scale[:3] + self.head_output_mean[:3]
        torque = torque_n * self.head_output_scale[3:] + self.head_output_mean[3:]
        force = bem_force + delta_force
        return {
            "y": torch.cat([force, torque], dim=1),
            "force": force,
            "torque": torque,
            "bem_force": bem_force,
            "kan_delta_force": delta_force,
        }


# =============================================================================
# 5. Loss、训练和评价
# =============================================================================

def 计算数据损失(pred: torch.Tensor, truth: torch.Tensor,
             scale: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return ((((pred - truth) / scale) ** 2) * weight).sum(dim=1).mean()


def 计算物理损失(result: dict, x: torch.Tensor, obs: torch.Tensor,
             scale: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """后续物理约束统一加在这里；当前 Newton-Euler 项与监督标签同源。"""
    angular_acc, linear_acc = obs[:, :3], obs[:, 3:]
    omega = x[:, -1, :3]
    inertia = x.new_tensor(无人机惯量)
    force_equation = 无人机质量 * linear_acc
    torque_equation = inertia * angular_acc + torch.linalg.cross(
        omega, inertia * omega, dim=1
    )
    lf = (((result["force"] - force_equation) / scale[:3]) ** 2).mean()
    lt = (((result["torque"] - torque_equation) / scale[3:]) ** 2).mean()
    return lf + lt, {"physics_force": lf, "physics_torque": lt}


@torch.no_grad()
def 评估(model, data, device, batch_size, scale, weight,
       physics_weight: float, keep_prediction: bool = False):
    x, y, obs, bem = data
    model.eval()
    sums = {"data": 0.0, "physics": 0.0, "total": 0.0}
    predictions = []
    for start in range(0, len(x), batch_size):
        xb, yb = x[start:start + batch_size].to(device), y[start:start + batch_size].to(device)
        ob, bb = obs[start:start + batch_size].to(device), bem[start:start + batch_size].to(device)
        result = model(xb, bb)
        dl = 计算数据损失(result["y"], yb, scale, weight)
        pl, _ = 计算物理损失(result, xb, ob, scale)
        total = dl + physics_weight * pl
        n = len(xb)
        for key, value in (("data", dl), ("physics", pl), ("total", total)):
            sums[key] += value.item() * n
        if keep_prediction:
            predictions.append(result["y"].cpu())
    return {k: v / len(x) for k, v in sums.items()}, torch.cat(predictions) if predictions else None


def 训练(train_data, val_data, statistics: dict, run_dir: Path, device: str,
       epochs: int, batch_size: int, physics_weight: float,
       early_stop_patience: int) -> Path:
    model = 冻结BEM物理KAN(statistics, device).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=学习率)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=余弦首周期, T_mult=余弦周期倍率, eta_min=最小学习率
    )
    scale = torch.tensor(statistics["loss_scale"], device=device)
    weight = torch.tensor(轴权重列表, device=device)
    config = {
        "architecture": "Exact frozen C++ BEM Force + TCN + last-frame skip concat + shared two-head KAN",
        "input_shape": [历史长度, len(输入列名)],
        "input_columns": 输入列名,
        "tcn_channels": [len(输入列名), 32, len(输入列名)],
        "tcn_kernel_sizes": [7, 5],
        "sample_alignment_history": 比较对齐历史长度,
        "last_frame_skip_concat": True,
        "shared_kan_width": [(历史长度 + 1) * len(输入列名), 128],
        "force_head_width": [128, 3],
        "torque_head_width": [128, 3],
        "epochs": epochs, "batch_size": batch_size,
        "physics_weight": physics_weight, "trainable_parameters": sum(p.numel() for p in params),
        "bem_trainable_parameters": 0,
        "torque_definition": "full torque, no BEM torque",
    }
    (run_dir / "training_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"可训练参数：{config['trainable_parameters']:,}；BEM 可训练参数：0")

    x, y, obs, bem = train_data
    best_val = early_reference = float("inf")
    bad_epochs = 0
    best_path = run_dir / "best_model.pt"
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x))
        sums = dict(data=0.0, physics=0.0, total=0.0)
        starts = range(0, len(x), batch_size)
        bar = tqdm(starts, desc=f"Epoch {epoch}/{epochs}")
        batch_count = (len(x) + batch_size - 1) // batch_size
        for batch_index, start in enumerate(bar):
            idx = order[start:start + batch_size]
            xb, yb = x[idx].to(device), y[idx].to(device)
            ob, bb = obs[idx].to(device), bem[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            result = model(xb, bb)
            dl = 计算数据损失(result["y"], yb, scale, weight)
            pl, _ = 计算物理损失(result, xb, ob, scale)
            total = dl + physics_weight * pl
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            optimizer.step()
            scheduler.step((epoch - 1) + (batch_index + 1) / batch_count)
            n = len(idx)
            for key, value in (("data", dl), ("physics", pl), ("total", total)):
                sums[key] += value.item() * n
            bar.set_postfix(loss=f"{total.item():.3f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

        val_metrics, _ = 评估(model, val_data, device, batch_size, scale, weight, physics_weight)
        record = {
            "epoch": epoch,
            "train_data_loss": sums["data"] / len(x),
            "train_physics_loss": sums["physics"] / len(x),
            "train_total_loss": sums["total"] / len(x),
            "val_data_loss": val_metrics["data"],
            "val_physics_loss": val_metrics["physics"],
            "val_total_loss": val_metrics["total"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(json.dumps(record, ensure_ascii=False))
        if val_metrics["total"] < best_val:
            best_val = val_metrics["total"]
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "statistics": statistics, "training_config": config}, best_path)
        if val_metrics["total"] < early_reference - 早停最小改善:
            early_reference, bad_epochs = val_metrics["total"], 0
        else:
            bad_epochs += 1
        if early_stop_patience and bad_epochs >= early_stop_patience:
            print(f"Early stopping：{bad_epochs} 个 epoch 没有明显改善")
            break
    return best_path


def 计算RMSE(prediction: np.ndarray, truth: np.ndarray) -> dict:
    error = prediction - truth
    out = {
        "samples": len(prediction),
        "force_rmse_N": float(np.sqrt(np.mean(error[:, :3] ** 2))),
        "torque_rmse_Nm": float(np.sqrt(np.mean(error[:, 3:] ** 2))),
    }
    for i, name in enumerate(["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]):
        out[f"{name}_rmse"] = float(np.sqrt(np.mean(error[:, i] ** 2)))
    return out


def 制作旧实验口径完整标签(文件列表: list[Path]) -> np.ndarray:
    """
    用于和旧 KAN 的 test_metrics.json 严格比较。

    旧实验的完整物理量定义为：数据中保存的 BEM 六维量 + residual 六维标签。
    新实验的 torque 标签增加了 omega×(I*omega)，所以必须额外报告这个旧口径，
    不能直接拿两个不同 torque 标签下的 RMSE 作比较。
    """
    labels = []
    model_columns = [
        "model_fx", "model_fy", "model_fz", "model_tx", "model_ty", "model_tz"
    ]
    residual_columns = [
        "residual_fx", "residual_fy", "residual_fz",
        "residual_tx", "residual_ty", "residual_tz",
    ]
    for file in 文件列表:
        data = 读取CSV(file)
        total = (
            data[model_columns].to_numpy(np.float32)
            + data[residual_columns].to_numpy(np.float32)
        )
        labels.append(total[比较对齐历史长度 - 1:])
    return np.concatenate(labels)


def 保存测试图(time: np.ndarray, pred: np.ndarray, truth: np.ndarray, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    names = ["Force x [N]", "Force y [N]", "Force z [N]",
             "Torque x [Nm]", "Torque y [Nm]", "Torque z [Nm]"]
    for i, name in enumerate(names):
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(time, truth[:, i], label="Ground truth", linewidth=0.8)
        ax.plot(time, pred[:, i], label="C++ BEM + KAN", linewidth=0.8)
        ax.set(title=name, xlabel="Time [s]")
        ax.grid(True); ax.legend(); fig.tight_layout()
        fig.savefig(directory / f"{name}.png", dpi=140)
        plt.close(fig)


def 主流程(args: argparse.Namespace) -> Path:
    np.random.seed(随机种子); torch.manual_seed(随机种子)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(随机种子)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = 输出根目录 / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    print("设备：", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    print("输出：", run_dir)

    train_files = 查找CSV(数据根目录 / "train")
    val_files = 查找CSV(数据根目录 / "validation")
    test_files = 查找CSV(数据根目录 / "test")
    max_samples = None
    epochs, batch_size = args.epochs, args.batch_size
    if args.quick:
        train_files, val_files, test_files = train_files[:2], val_files[:1], test_files[:1]
        max_samples, epochs, batch_size = 4096, 1, min(batch_size, 64)

    cache_report = 准备全部BEM缓存(
        train_files + val_files + test_files, args.cache_workers, args.rebuild_cpp_cache
    )
    (run_dir / "cpp_bem_cache_report.json").write_text(
        json.dumps(cache_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    statistics = 计算训练集统计(train_files)
    (run_dir / "statistics.json").write_text(
        json.dumps(statistics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    train = 制作历史窗口(train_files, max_samples)[:4]
    val = 制作历史窗口(val_files, max_samples)[:4]
    print("训练/validation：", tuple(train[0].shape), tuple(val[0].shape))
    best_path = 训练(train, val, statistics, run_dir, device, epochs, batch_size,
                   args.physics_weight, args.early_stop_patience)

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model = 冻结BEM物理KAN(checkpoint["statistics"], device).to(device)
    model.load_state_dict(checkpoint["model"])
    test_full = 制作历史窗口(test_files, max_samples)
    test = test_full[:4]
    scale = torch.tensor(statistics["loss_scale"], device=device)
    weight = torch.tensor(轴权重列表, device=device)
    _, prediction = 评估(model, test, device, batch_size, scale, weight,
                       args.physics_weight, keep_prediction=True)
    prediction_numpy = prediction.numpy()
    metrics = 计算RMSE(prediction_numpy, test[1].numpy())
    metrics["best_epoch"] = int(checkpoint["epoch"])
    legacy_metrics = 计算RMSE(
        prediction_numpy, 制作旧实验口径完整标签(test_files)
    )

    baseline_path = Path("/root/autodl-tmp/neurobem/pykan_python_runs/20260714-110323/双头/test_metrics.json")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    metrics["baseline"] = {
        "run": str(baseline_path.parent.parent),
        "force_rmse_N": baseline["force_rmse_N"],
        "torque_rmse_Nm": baseline["torque_rmse_Nm"],
    }
    metrics["legacy_comparable_metrics"] = legacy_metrics
    metrics["relative_to_baseline_percent_same_legacy_target"] = {
        "force": 100.0 * (legacy_metrics["force_rmse_N"] / baseline["force_rmse_N"] - 1.0),
        "torque": 100.0 * (legacy_metrics["torque_rmse_Nm"] / baseline["torque_rmse_Nm"] - 1.0),
    }
    (run_dir / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    display_file = 数据根目录 / "test" / "bem_2021-02-23-10-48-03_seg_2.csv"
    if display_file not in test_files:
        display_file = test_files[0]
    display_full = 制作历史窗口([display_file], None, 保留时间=True)
    _, display_pred = 评估(model, display_full[:4], device, batch_size, scale, weight,
                          args.physics_weight, keep_prediction=True)
    保存测试图(display_full[4], display_pred.numpy(), display_full[1].numpy(), run_dir / "test_plots")

    history = pd.read_csv(run_dir / "history.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(history["epoch"], history["train_total_loss"], label="Train")
    ax.plot(history["epoch"], history["val_total_loss"], label="Validation")
    ax.grid(True); ax.legend(); fig.tight_layout()
    fig.savefig(run_dir / "loss_curve.png", dpi=150); plt.close(fig)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("完成：", run_dir)
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="冻结原 C++ BEM Force 的物理 KAN")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--epochs", type=int, default=正式训练轮数)
    parser.add_argument("--batch_size", type=int, default=正式批大小)
    parser.add_argument("--physics_weight", type=float, default=0.0)
    parser.add_argument("--early_stop_patience", type=int, default=早停耐心)
    parser.add_argument("--cache_workers", type=int, default=8)
    parser.add_argument("--rebuild_cpp_cache", action="store_true")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.cache_workers <= 0:
        parser.error("epochs、batch_size、cache_workers 必须大于0")
    if args.physics_weight < 0 or args.early_stop_patience < 0:
        parser.error("physics_weight 和 early_stop_patience 不能为负数")
    主流程(args)
