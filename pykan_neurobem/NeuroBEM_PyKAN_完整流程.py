"""
NeuroBEM + PyKAN 单文件完整流程

默认用全量数据训练 TCN + 共享双头 KAN，最多 50 epoch：

    conda run --no-capture-output -n kan_uav \
      python pykan_neurobem/NeuroBEM_PyKAN_完整流程.py

先用少量数据检查整个流程：

    conda run --no-capture-output -n kan_uav \
      python pykan_neurobem/NeuroBEM_PyKAN_完整流程.py --quick

手动调整 epoch、batch size 和 early stopping 耐心值：

    conda run --no-capture-output -n kan_uav \
      python pykan_neurobem/NeuroBEM_PyKAN_完整流程.py \
      --epochs 50 --batch_size 1024 --early_stop_patience 8
"""

from __future__ import annotations

import argparse
import json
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
# 1. 常用设置
# =============================================================================

数据根目录 = Path("/root/autodl-tmp/neurobem/full_split/bem")
输出根目录 = Path("/root/autodl-tmp/neurobem/pykan_python_runs")

随机种子 = 42
历史长度 = 20
正式训练轮数 = 50
正式批大小 = 1024
学习率 = 1e-3
最小学习率 = 1e-5
余弦首周期 = 10
余弦周期倍率 = 2
早停耐心值 = 8
早停最小改善 = 1e-4

# Fz 的权重为 3，其余轴为 1，与原 NeuroBEM 配置相同。

weight = [1, 1, 3, 1, 1, 1]



# =============================================================================
# 2. CSV 列名和输入输出定义
# =============================================================================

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

# 与原 NeuroBEM 相同：角速度 3 维、线速度 3 维、电机转速 4 维。
输入列名 = [
    "ang vel x", "ang vel y", "ang vel z",
    "vel x", "vel y", "vel z",
    "mot 1", "mot 2", "mot 3", "mot 4",
]

标签列名 = [
    "residual_fx", "residual_fy", "residual_fz",
    "residual_tx", "residual_ty", "residual_tz",
]

# 绘图需要时间和 BEM 的六维输出。
信息列名 = [
    "t", "model_fx", "model_fy", "model_fz",
    "model_tx", "model_ty", "model_tz",
]


# =============================================================================
# 3. 数据读取、归一化和历史窗口
# =============================================================================

def 查找CSV(目录: Path) -> list[Path]:
    """找到目录下所有 bem_*.csv，并按文件名排序。"""
    文件 = sorted(目录.rglob("bem_*.csv"))
    if not 文件:
        raise FileNotFoundError(f"在 {目录} 下没有找到 bem_*.csv")
    return 文件


def 读取CSV(文件: Path) -> pd.DataFrame:
    """读取一个没有表头的 NeuroBEM CSV。"""
    数据 = pd.read_csv(文件, names=全部列名, header=None)
    if 数据.shape[1] != len(全部列名):
        raise ValueError(f"{文件} 有 {数据.shape[1]} 列，预期 {len(全部列名)} 列")
    return 数据


def 计算训练集归一化参数(训练文件: list[Path]) -> dict:
    """只用训练集计算均值和标准差，避免 validation/test 信息泄漏。"""
    输入总和 = 输入平方和 = 标签总和 = 标签平方和 = None
    样本数 = 0

    for 文件 in tqdm(训练文件, desc="计算归一化参数"):
        数据 = 读取CSV(文件)
        输入 = 数据[输入列名].to_numpy(np.float64)
        标签 = 数据[标签列名].to_numpy(np.float64)
        样本数 += len(数据)

        if 输入总和 is None:
            输入总和 = 输入.sum(0)
            输入平方和 = (输入 ** 2).sum(0)
            标签总和 = 标签.sum(0)
            标签平方和 = (标签 ** 2).sum(0)
        else:
            输入总和 += 输入.sum(0)
            输入平方和 += (输入 ** 2).sum(0)
            标签总和 += 标签.sum(0)
            标签平方和 += (标签 ** 2).sum(0)

    输入均值 = 输入总和 / 样本数
    标签均值 = 标签总和 / 样本数
    输入标准差 = np.sqrt(np.maximum(输入平方和 / 样本数 - 输入均值 ** 2, 1e-12))
    标签标准差 = np.sqrt(np.maximum(标签平方和 / 样本数 - 标签均值 ** 2, 1e-12))

    return {
        "input_mean": 输入均值.tolist(),
        "input_std": 输入标准差.tolist(),
        "output_mean": 标签均值.tolist(),
        "output_std": 标签标准差.tolist(),
    }


def 制作历史窗口(
    文件列表: list[Path],
    归一化参数: dict,
    最多样本数: int | None = None,
    包含绘图信息: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray | None]:
    """
    将连续 CSV 变成监督学习样本。

    输入为连续 20 帧，每帧 10 个特征，因此展平后是 200 维；
    标签是第 20 帧对应的六维 residual。
    """
    输入均值 = np.asarray(归一化参数["input_mean"], dtype=np.float32)
    输入标准差 = np.asarray(归一化参数["input_std"], dtype=np.float32)
    标签均值 = np.asarray(归一化参数["output_mean"], dtype=np.float32)
    标签标准差 = np.asarray(归一化参数["output_std"], dtype=np.float32)

    所有输入, 所有标签, 所有信息 = [], [], []

    for 文件 in tqdm(文件列表, desc="制作历史窗口"):
        数据 = 读取CSV(文件)
        输入 = (数据[输入列名].to_numpy(np.float32) - 输入均值) / 输入标准差
        标签 = (数据[标签列名].to_numpy(np.float32) - 标签均值) / 标签标准差

        # 每个 end 对应一个窗口的最后一帧。
        end = np.arange(历史长度 - 1, len(数据))
        窗口编号 = end[:, None] - np.arange(历史长度 - 1, -1, -1)[None, :]

        所有输入.append(输入[窗口编号].reshape(len(end), -1))
        所有标签.append(标签[end])
        if 包含绘图信息:
            所有信息.append(数据[信息列名].to_numpy(np.float32)[end])

    输入数组 = np.concatenate(所有输入).astype(np.float32)
    标签数组 = np.concatenate(所有标签).astype(np.float32)
    信息数组 = np.concatenate(所有信息) if 包含绘图信息 else None

    # 快速测试时固定随机抽样，正式训练最多样本数为 None。
    if 最多样本数 is not None and len(输入数组) > 最多样本数:
        选择 = np.random.default_rng(随机种子).choice(
            len(输入数组), 最多样本数, replace=False
        )
        输入数组 = 输入数组[选择]
        标签数组 = 标签数组[选择]
        if 信息数组 is not None:
            信息数组 = 信息数组[选择]

    return torch.from_numpy(输入数组), torch.from_numpy(标签数组), 信息数组


def 反归一化标签(数据: np.ndarray, 归一化参数: dict) -> np.ndarray:
    """将归一化输出恢复为 N 和 Nm。"""
    标准差 = np.asarray(归一化参数["output_std"])
    均值 = np.asarray(归一化参数["output_mean"])
    return 数据 * 标准差 + 均值


# =============================================================================
# 4. TCN + 共享双头 KAN
# =============================================================================

class NeuroBEM_KAN(torch.nn.Module):
    """
    本项目唯一使用的模型结构：

        [batch, 20, 10]
             ↓
        TCN（10→32→10，残差连接，保持 20×10）
             ↓
        展平为 200 维
             ↓
        共享 KAN：200→128
          ┌─────┴─────┐
          ↓           ↓
      Force KAN    Torque KAN
       128→64→3     128→64→3

    """

    def __init__(self, 设备: str):
        super().__init__()
        公共参数 = dict(
            grid=3,
            k=3,
            device=设备,
            symbolic_enabled=False,
            auto_save=False,
            save_act=False,
        )

        # 两层时间卷积都使用奇数 kernel 和 same padding，
        # 因此输出仍是 20×10，展平后正好为 200 维。
        self.tcn = torch.nn.Sequential(
            torch.nn.Conv1d(len(输入列名), 32, kernel_size=7, padding=3),
            torch.nn.LeakyReLU(negative_slope=0.2),
            torch.nn.Conv1d(32, len(输入列名), kernel_size=5, padding=2),
        )
        self.tcn_activation = torch.nn.LeakyReLU(negative_slope=0.2)
        self.shared_kan = KAN(
            width=[历史长度 * len(输入列名), 128],
            seed=随机种子,
            **公共参数,
        )
        self.force_kan = KAN(
            width=[128, 64, 3], seed=随机种子 + 1, **公共参数
        )
        self.torque_kan = KAN(
            width=[128, 64, 3], seed=随机种子 + 2, **公共参数
        )

    def forward(self, 输入: torch.Tensor) -> torch.Tensor:
        # Conv1d 要求 [batch, channel, time]。TCN 输出与原输入
        # 相加形成残差连接，避免丢失原始速度/电机信息。
        时序输入 = 输入.reshape(输入.shape[0], 历史长度, len(输入列名))
        时序输入 = 时序输入.permute(0, 2, 1)
        时序特征 = self.tcn_activation(self.tcn(时序输入) + 时序输入)
        展平特征 = 时序特征.permute(0, 2, 1).reshape(输入.shape[0], -1)
        共享特征 = self.shared_kan(展平特征)
        force = self.force_kan(共享特征)
        torque = self.torque_kan(共享特征)
        return torch.cat([force, torque], dim=1)


def 从检查点创建模型(检查点: dict, 设备: str) -> NeuroBEM_KAN:
    """创建唯一的 TCN + 共享双头 KAN 并加载参数。"""
    模型 = NeuroBEM_KAN(设备).to(设备)
    模型.load_state_dict(检查点["model"])
    return 模型


def 计算损失(预测: torch.Tensor, 标签: torch.Tensor, 轴权重: torch.Tensor) -> torch.Tensor:
    """六个轴加权求和，再对 batch 取平均。"""
    return ((预测 - 标签) ** 2 * 轴权重).sum(dim=1).mean()


@torch.no_grad()
def 分批预测(
    模型: NeuroBEM_KAN,
    输入: torch.Tensor,
    设备: str,
    批大小: int,
) -> torch.Tensor:
    模型.eval()
    结果 = []
    for 起点 in range(0, len(输入), 批大小):
        结果.append(模型(输入[起点:起点 + 批大小].to(设备)).cpu())
    return torch.cat(结果)


# =============================================================================
# 5. 训练模型
# =============================================================================

def 训练模型(
    训练输入: torch.Tensor,
    训练标签: torch.Tensor,
    验证输入: torch.Tensor,
    验证标签: torch.Tensor,
    归一化参数: dict,
    运行目录: Path,
    设备: str,
    训练轮数: int,
    批大小: int,
    早停耐心: int,
) -> dict:
    """训练 TCN + 共享双头 KAN，并按 validation loss 保存最佳模型。"""
    print("\n" + "=" * 22 + " 开始训练 TCN + 共享双头 KAN " + "=" * 22)
    模型目录 = 运行目录 / "双头"
    模型目录.mkdir(parents=True, exist_ok=True)

    模型 = NeuroBEM_KAN(设备).to(设备)
    优化器 = torch.optim.Adam(模型.parameters(), lr=学习率)
    # CosineAnnealingWarmRestarts 调整的是学习率，不是 loss 公式。
    # 第一个周期为 10 epoch，后续周期长度依次翻倍。
    学习率调度器 = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        优化器,
        T_0=余弦首周期,
        T_mult=余弦周期倍率,
        eta_min=最小学习率,
    )
    轴权重 = torch.tensor(轴权重列表, dtype=torch.float32, device=设备)

    参数量 = sum(p.numel() for p in 模型.parameters() if p.requires_grad)
    print(f"可训练参数量：{参数量:,}")
    print(
        f"学习率：{learning_rate_text(学习率)} → {learning_rate_text(最小学习率)}，"
        f"Cosine warm restarts T_0={余弦首周期}, T_mult={余弦周期倍率}"
    )
    print(f"Early stopping：patience={早停耐心}, min_delta={早停最小改善}")

    训练设置 = {
        "architecture": "TCN共享双头",
        "max_epochs": 训练轮数,
        "batch_size": 批大小,
        "optimizer": "Adam",
        "initial_lr": 学习率,
        "scheduler": "CosineAnnealingWarmRestarts",
        "scheduler_T_0_epochs": 余弦首周期,
        "scheduler_T_mult": 余弦周期倍率,
        "scheduler_eta_min": 最小学习率,
        "early_stopping_patience": 早停耐心,
        "early_stopping_min_delta": 早停最小改善,
        "trainable_parameters": 参数量,
    }
    (模型目录 / "training_config.json").write_text(
        json.dumps(训练设置, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    最佳验证损失 = float("inf")
    早停参考损失 = float("inf")
    未改善轮数 = 0
    最佳模型路径 = 模型目录 / "best_model.pt"
    训练记录 = []

    for epoch in range(1, 训练轮数 + 1):
        模型.train()
        顺序 = torch.randperm(len(训练输入))
        累计损失 = 0.0
        总批数 = (len(训练输入) + 批大小 - 1) // 批大小

        进度条 = tqdm(
            range(0, len(训练输入), 批大小),
            desc=f"Epoch {epoch}/{训练轮数}",
        )
        for 批编号, 起点 in enumerate(进度条):
            编号 = 顺序[起点:起点 + 批大小]
            x = 训练输入[编号].to(设备)
            y = 训练标签[编号].to(设备)

            优化器.zero_grad(set_to_none=True)
            loss = 计算损失(模型(x), y, 轴权重)
            loss.backward()
            优化器.step()
            # 使用 epoch 小数让余弦曲线在每个 batch 平滑更新。
            学习率调度器.step((epoch - 1) + (批编号 + 1) / 总批数)

            累计损失 += loss.item() * len(编号)
            当前学习率 = 优化器.param_groups[0]["lr"]
            进度条.set_postfix(loss=f"{loss.item():.4f}", lr=f"{当前学习率:.2e}")

        训练损失 = 累计损失 / len(训练输入)
        验证预测 = 分批预测(模型, 验证输入, 设备, 批大小)
        验证损失 = 计算损失(
            验证预测.to(设备), 验证标签.to(设备), 轴权重
        ).item()

        记录 = {
            "epoch": epoch,
            "train_loss": 训练损失,
            "val_loss": 验证损失,
            "learning_rate": 优化器.param_groups[0]["lr"],
        }
        训练记录.append(记录)
        pd.DataFrame(训练记录).to_csv(模型目录 / "history.csv", index=False)

        if 验证损失 < 最佳验证损失:
            最佳验证损失 = 验证损失
            torch.save(
                {
                    "model": 模型.state_dict(),
                    "architecture": "TCN共享双头",
                    "epoch": epoch,
                    "normalization": 归一化参数,
                    "training_config": 训练设置,
                },
                最佳模型路径,
            )

        # Early stopping 要求 validation loss 至少下降 min_delta。
        if 验证损失 < 早停参考损失 - 早停最小改善:
            早停参考损失 = 验证损失
            未改善轮数 = 0
        else:
            未改善轮数 += 1

        print(
            f"Epoch {epoch}: train={训练损失:.5f}, "
            f"val={验证损失:.5f}, best={最佳验证损失:.5f}, "
            f"early_stop={未改善轮数}/{早停耐心}"
        )

        if 早停耐心 > 0 and 未改善轮数 >= 早停耐心:
            print(
                f"Early stopping 触发：连续 {早停耐心} epoch "
                f"没有至少 {早停最小改善} 的 validation 改善。"
            )
            break

    del 模型, 优化器
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "最佳模型": 最佳模型路径,
        "训练记录": pd.DataFrame(训练记录),
    }


def learning_rate_text(value: float) -> str:
    """用紧凑的科学计数法显示学习率。"""
    return f"{value:.1e}"


# =============================================================================
# 6. 测试指标与效果图
# =============================================================================

def 计算测试指标(预测: np.ndarray, 真实值: np.ndarray, 最佳epoch: int) -> dict:
    误差 = 预测 - 真实值
    指标 = {
        "best_epoch": int(最佳epoch),
        "test_samples": len(预测),
        "force_rmse_N": float(np.sqrt(np.mean(误差[:, :3] ** 2))),
        "torque_rmse_Nm": float(np.sqrt(np.mean(误差[:, 3:] ** 2))),
    }
    for i, 名称 in enumerate(["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]):
        指标[f"{名称}_rmse"] = float(np.sqrt(np.mean(误差[:, i] ** 2)))
    return 指标


残差图名称 = [
    "Res. Force x [N]", "Res. Force y [N]", "Res. Force z [N]",
    "Res. Torque x [Nm]", "Res. Torque y [Nm]", "Res. Torque z [Nm]",
]
总量图名称 = [
    "Tot. Force x [N]", "Tot. Force y [N]", "Tot. Force z [N]",
    "Tot. Torque x [Nm]", "Tot. Torque y [Nm]", "Tot. Torque z [Nm]",
]


def 保存效果图和CSV(
    预测: np.ndarray,
    真实值: np.ndarray,
    测试信息: np.ndarray,
    输出目录: Path,
) -> None:
    """生成 6 张 residual 图、6 张 BEM+KAN 图以及六轴总览。"""
    输出目录.mkdir(parents=True, exist_ok=True)
    时间 = 测试信息[:, 0]
    BEM输出 = 测试信息[:, 1:7]

    # 图片最多画 50000 个点，CSV 仍保存全部测试点。
    if len(预测) <= 50000:
        画图编号 = np.arange(len(预测))
    else:
        画图编号 = np.linspace(0, len(预测) - 1, 50000, dtype=np.int64)

    for i, 名称 in enumerate(残差图名称):
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(时间[画图编号], 预测[画图编号, i], label="KAN prediction", linewidth=0.8)
        ax.plot(时间[画图编号], 真实值[画图编号, i], label="Ground truth", linewidth=0.8)
        ax.set_title(名称)
        ax.set_xlabel("Time [s]")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(输出目录 / f"{名称}.png", dpi=140)
        plt.close(fig)

        pd.DataFrame({
            "time": 时间,
            "ground_truth_residual": 真实值[:, i],
            "kan_prediction": 预测[:, i],
        }).to_csv(输出目录 / f"{名称}.csv", index=False)

    for i, 名称 in enumerate(总量图名称):
        预测总量 = BEM输出[:, i] + 预测[:, i]
        真实总量 = BEM输出[:, i] + 真实值[:, i]

        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(时间[画图编号], 预测总量[画图编号], label="BEM + KAN", linewidth=0.8)
        ax.plot(时间[画图编号], 真实总量[画图编号], label="Ground truth", linewidth=0.8)
        ax.plot(时间[画图编号], BEM输出[画图编号, i], label="BEM", linewidth=0.8)
        ax.set_title(名称)
        ax.set_xlabel("Time [s]")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(输出目录 / f"{名称}.png", dpi=140)
        plt.close(fig)

        pd.DataFrame({
            "time": 时间,
            "ground_truth": 真实总量,
            "bem_plus_kan": 预测总量,
            "bem_prediction": BEM输出[:, i],
        }).to_csv(输出目录 / f"{名称}.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for i, ax in enumerate(axes.flat):
        ax.plot(时间[画图编号], BEM输出[画图编号, i] + 预测[画图编号, i],
                label="BEM + KAN", linewidth=0.7)
        ax.plot(时间[画图编号], BEM输出[画图编号, i] + 真实值[画图编号, i],
                label="Ground truth", linewidth=0.7)
        ax.plot(时间[画图编号], BEM输出[画图编号, i],
                label="BEM", linewidth=0.7)
        ax.set_title(总量图名称[i])
        ax.grid(True)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(输出目录 / "test_overview.png", dpi=140)
    plt.close(fig)


def 测试模型(
    最佳模型路径: Path,
    测试输入: torch.Tensor,
    测试标签: torch.Tensor,
    展示输入: torch.Tensor,
    展示标签: torch.Tensor,
    展示信息: np.ndarray,
    归一化参数: dict,
    运行目录: Path,
    设备: str,
    批大小: int,
) -> dict:
    检查点 = torch.load(最佳模型路径, map_location=设备, weights_only=False)
    模型 = 从检查点创建模型(检查点, 设备)

    预测归一化 = 分批预测(模型, 测试输入, 设备, 批大小).numpy()
    预测 = 反归一化标签(预测归一化, 归一化参数)
    真实值 = 反归一化标签(测试标签.numpy(), 归一化参数)

    指标 = 计算测试指标(预测, 真实值, 检查点["epoch"])
    模型目录 = 运行目录 / "双头"
    (模型目录 / "test_metrics.json").write_text(
        json.dumps(指标, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 完整 test 只用于计算指标。效果图只画一个连续 segment，
    # 避免多个 flight 的局部时间轴重叠或被强行连线。
    展示预测归一化 = 分批预测(模型, 展示输入, 设备, 批大小).numpy()
    展示预测 = 反归一化标签(展示预测归一化, 归一化参数)
    展示真实值 = 反归一化标签(展示标签.numpy(), 归一化参数)
    保存效果图和CSV(
        展示预测, 展示真实值, 展示信息, 模型目录 / "test_plots"
    )

    del 模型
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 指标


# =============================================================================
# 7. 主流程
# =============================================================================

def 主流程(
    快速测试: bool,
    最大epoch: int = 正式训练轮数,
    正式batch: int = 正式批大小,
    早停耐心: int = 早停耐心值,
) -> Path:
    np.random.seed(随机种子)
    torch.manual_seed(随机种子)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(随机种子)

    设备 = "cuda" if torch.cuda.is_available() else "cpu"
    训练轮数 = 1 if 快速测试 else 最大epoch
    批大小 = 64 if 快速测试 else 正式batch
    最多样本数 = 5000 if 快速测试 else None

    运行目录 = 输出根目录 / datetime.now().strftime("%Y%m%d-%H%M%S")
    运行目录.mkdir(parents=True, exist_ok=False)

    print("训练设备：", 设备)
    if 设备 == "cuda":
        print("GPU：", torch.cuda.get_device_name(0))
    print("模型：TCN + 共享双头 KAN")
    print(f"最大 epoch：{训练轮数}，batch size：{批大小}，early-stop patience：{早停耐心}")
    print("输出目录：", 运行目录)

    训练文件 = 查找CSV(数据根目录 / "train")
    验证文件 = 查找CSV(数据根目录 / "validation")
    测试文件 = 查找CSV(数据根目录 / "test")

    # 快速模式只读取少量文件，从而快速检查全流程。
    if 快速测试:
        训练文件 = 训练文件[:2]
        验证文件 = 验证文件[:1]
        测试文件 = 测试文件[:1]

    print(
        f"文件数：train={len(训练文件)}, "
        f"validation={len(验证文件)}, test={len(测试文件)}"
    )

    归一化参数 = 计算训练集归一化参数(训练文件)
    (运行目录 / "normalization.json").write_text(
        json.dumps(归一化参数, indent=2), encoding="utf-8"
    )

    训练输入, 训练标签, _ = 制作历史窗口(
        训练文件, 归一化参数, 最多样本数
    )
    验证输入, 验证标签, _ = 制作历史窗口(
        验证文件, 归一化参数, 最多样本数
    )
    print("训练输入：", tuple(训练输入.shape), "验证输入：", tuple(验证输入.shape))

    训练结果 = 训练模型(
        训练输入, 训练标签, 验证输入, 验证标签,
        归一化参数, 运行目录, 设备, 训练轮数, 批大小, 早停耐心,
    )

    # 保存 validation loss 曲线。
    记录 = 训练结果["训练记录"]
    plt.figure(figsize=(9, 4))
    plt.plot(记录["epoch"], 记录["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted MSE")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(运行目录 / "validation_loss.png", dpi=150)
    plt.close()

    # 完整 test 用于最终指标，不再把所有 flight 画到同一张图中。
    测试输入, 测试标签, _ = 制作历史窗口(
        测试文件, 归一化参数, 最多样本数
    )

    # 原 061000 NN 图只画了 bem_2021-02-18-17-42-11_seg_2.csv。
    # 该 flight 在当前全量划分中属于 validation，因此这里选取一个真正
    # 属于当前 test split 的连续 segment，用于生成可读的效果图。
    # 该片段持续约 29 秒，速度、残差和角速度均较接近 test 集主体分布，
    # 比很短的 seg_1 更适合作为定性展示。
    展示文件 = 数据根目录 / "test" / "bem_2021-02-23-10-48-03_seg_2.csv"
    展示输入, 展示标签, 展示信息 = 制作历史窗口(
        [展示文件], 归一化参数, None, 包含绘图信息=True
    )
    print("完整 test 窗口数：", len(测试输入))
    print("效果图使用：", 展示文件.name, "窗口数：", len(展示输入))

    指标 = 测试模型(
        训练结果["最佳模型"],
        测试输入,
        测试标签,
        展示输入,
        展示标签,
        展示信息,
        归一化参数,
        运行目录,
        设备,
        批大小,
    )
    pd.DataFrame([指标]).to_csv(运行目录 / "test_metrics_summary.csv", index=False)

    print("\n全部完成，测试结果：")
    print(json.dumps(指标, indent=2, ensure_ascii=False))
    print("\n输出目录：", 运行目录)
    return 运行目录


if __name__ == "__main__":
    参数解析器 = argparse.ArgumentParser(description="NeuroBEM + PyKAN 完整训练流程")
    参数解析器.add_argument(
        "--quick", action="store_true", help="只训练 1 epoch，快速检查流程"
    )
    参数解析器.add_argument(
        "--epochs", type=int, default=正式训练轮数,
        help="最大训练 epoch，默认 50；可能被 early stopping 提前结束",
    )
    参数解析器.add_argument(
        "--batch_size", type=int, default=正式批大小,
        help="正式训练 batch size，默认 1024",
    )
    参数解析器.add_argument(
        "--early_stop_patience", type=int, default=早停耐心值,
        help="validation 连续多少 epoch 无明显改善后早停，0 表示关闭",
    )
    参数 = 参数解析器.parse_args()
    if 参数.epochs <= 0 or 参数.batch_size <= 0 or 参数.early_stop_patience < 0:
        参数解析器.error("epochs/batch_size 必须大于 0，early_stop_patience 不能小于 0")
    主流程(
        参数.quick,
        参数.epochs,
        参数.batch_size,
        参数.early_stop_patience,
    )
