"""
使用已经训练好的 NN 和 KAN，批量生成每个 test flight 的对比图。

这个文件只做推理和画图，不会重新训练。默认使用：

- NN:  /root/autodl-tmp/neurobem/full_train_logs/20260711-072750
- KAN: /root/autodl-tmp/neurobem/pykan_python_runs/20260714-084728
- test split: /root/autodl-tmp/neurobem/full_split/bem/test

默认对 NN 官方 testset.txt 中的 13 个 testcase 画图：

    cd /root/neurobem/Python
    conda run --no-capture-output -n kan_uav \
      python pykan_neurobem/批量展示NN和KAN测试Flights.py

如果要画完整 flight-disjoint test split 中的 31 个 segment：

    conda run --no-capture-output -n kan_uav \
      python pykan_neurobem/批量展示NN和KAN测试Flights.py --all_segments

输出结构：

    <运行目录>/
      split_verification.json
      metrics_summary.csv
      flight_2021-02-18-13-44-23/
        bem_2021-02-18-13-44-23_seg_2/
          NN/
          KAN/
          NN_vs_KAN/
          metrics.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# 在导入 TensorFlow 之前设置日志等级，减少无关的 CUDA 日志。
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import torch
import yaml
from tqdm import tqdm


# 直接执行本文件时，保证能导入 pykan_neurobem。
项目Python目录 = Path(__file__).resolve().parent.parent
if str(项目Python目录) not in sys.path:
    sys.path.insert(0, str(项目Python目录))

from pykan_neurobem.NeuroBEM_PyKAN_完整流程 import (  # noqa: E402
    NeuroBEM_KAN,
    全部列名,
    历史长度,
    反归一化标签,
    输入列名,
    标签列名,
    从检查点创建模型,
)


默认NN运行 = Path("/root/autodl-tmp/neurobem/full_train_logs/20260711-072750")
默认KAN运行 = Path("/root/autodl-tmp/neurobem/pykan_python_runs/20260714-110323")
默认测试目录 = Path("/root/autodl-tmp/neurobem/full_split/bem/test")
默认划分清单 = Path("/root/autodl-tmp/neurobem/full_split/split_manifest.json")
默认官方测试列表 = Path("/root/autodl-tmp/neurobem/data/testset.txt")
默认输出根目录 = Path("/root/autodl-tmp/neurobem/nn_kan_test_flights")


残差名称 = [
    "Res. Force x [N]",
    "Res. Force y [N]",
    "Res. Force z [N]",
    "Res. Torque x [Nm]",
    "Res. Torque y [Nm]",
    "Res. Torque z [Nm]",
]
总量名称 = [
    "Tot. Force x [N]",
    "Tot. Force y [N]",
    "Tot. Force z [N]",
    "Tot. Torque x [Nm]",
    "Tot. Torque y [Nm]",
    "Tot. Torque z [Nm]",
]
轴名 = ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]


def 读取CSV(文件: Path) -> pd.DataFrame:
    """读取一个无表头的 NeuroBEM BEM CSV。"""
    数据 = pd.read_csv(文件, names=全部列名, header=None)
    if 数据.shape[1] != len(全部列名):
        raise ValueError(
            f"{文件} 有 {数据.shape[1]} 列，预期 {len(全部列名)} 列"
        )
    if len(数据) < 历史长度:
        raise ValueError(f"{文件} 只有 {len(数据)} 行，无法制作 {历史长度} 帧窗口")
    return 数据


def 制作原始窗口(文件: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    使用与原 NN 完全相同的 20 帧窗口。

    返回：未归一化输入 [N,20,10]、residual 真值 [N,6]、
    时间 [N]、BEM 六维输出 [N,6]。
    """
    数据 = 读取CSV(文件)
    原始输入 = 数据[输入列名].to_numpy(np.float32)

    # 窗口结束位置为 19, 20, ...，标签取窗口最后一帧。
    结束位置 = np.arange(历史长度 - 1, len(数据))
    窗口索引 = 结束位置[:, None] - np.arange(历史长度 - 1, -1, -1)[None, :]
    输入窗口 = 原始输入[窗口索引]
    真值 = 数据[标签列名].to_numpy(np.float32)[结束位置]
    时间 = 数据["t"].to_numpy(np.float32)[结束位置]
    BEM输出 = 数据[
        ["model_fx", "model_fy", "model_fz", "model_tx", "model_ty", "model_tz"]
    ].to_numpy(np.float32)[结束位置]
    return 输入窗口, 真值, 时间, BEM输出


def 读取NN归一化(运行目录: Path) -> dict[str, np.ndarray]:
    配置 = yaml.safe_load((运行目录 / "all.yaml").read_text(encoding="utf-8"))
    return {
        # 先保留 YAML 中的 float64 精度，用于核对 NN/KAN
        # 是否真的使用同一套训练集统计量。输入模型时
        # TensorFlow 会再显式转成 float32。
        "input_mean": np.asarray(配置["means_in"], dtype=np.float64),
        "input_std": np.asarray(配置["stds_in"], dtype=np.float64),
        "output_mean": np.asarray(配置["means_out"], dtype=np.float64),
        "output_std": np.asarray(配置["stds_out"], dtype=np.float64),
    }


def 读取KAN归一化(运行目录: Path) -> dict:
    return json.loads((运行目录 / "normalization.json").read_text(encoding="utf-8"))


def 加载NN(运行目录: Path):
    """加载原 NeuroBEM TensorFlow SavedModel。"""
    模型目录 = 运行目录 / "best_model"
    if not (模型目录 / "saved_model.pb").is_file():
        raise FileNotFoundError(f"找不到 NN SavedModel：{模型目录}")
    模型 = tf.saved_model.load(str(模型目录))
    return 模型.signatures["serving_default"]


def 加载KAN(运行目录: Path, 设备: str) -> tuple[NeuroBEM_KAN, dict]:
    """加载已训练的双头 KAN checkpoint。"""
    模型文件 = 运行目录 / "双头" / "best_model.pt"
    if not 模型文件.is_file():
        raise FileNotFoundError(f"找不到 KAN checkpoint：{模型文件}")
    检查点 = torch.load(模型文件, map_location=设备, weights_only=False)
    if 检查点.get("architecture") != "TCN共享双头":
        raise ValueError("该 checkpoint 不是精简后的 TCN共享双头 KAN")
    模型 = 从检查点创建模型(检查点, 设备)
    模型.eval()
    return 模型, 检查点


def NN预测(
    推理函数,
    原始输入: np.ndarray,
    归一化: dict[str, np.ndarray],
    批大小: int,
) -> np.ndarray:
    """TensorFlow NN 分批推理，输出恢复为 N/Nm。"""
    输入 = (原始输入 - 归一化["input_mean"]) / 归一化["input_std"]
    所有预测 = []
    for 起点 in range(0, len(输入), 批大小):
        批输入 = tf.convert_to_tensor(输入[起点 : 起点 + 批大小], tf.float32)
        输出字典 = 推理函数(inputs=批输入)
        预测 = next(iter(输出字典.values())).numpy().reshape(-1, 6)
        所有预测.append(预测)
    归一化预测 = np.concatenate(所有预测)
    return 归一化预测 * 归一化["output_std"] + 归一化["output_mean"]


@torch.no_grad()
def KAN预测(
    模型: NeuroBEM_KAN,
    原始输入: np.ndarray,
    归一化: dict,
    设备: str,
    批大小: int,
) -> np.ndarray:
    """PyKAN 分批推理，输出恢复为 N/Nm。"""
    输入均值 = np.asarray(归一化["input_mean"], dtype=np.float32)
    输入标准差 = np.asarray(归一化["input_std"], dtype=np.float32)
    输入 = ((原始输入 - 输入均值) / 输入标准差).reshape(len(原始输入), -1)
    输入 = torch.from_numpy(输入.astype(np.float32, copy=False))

    所有预测 = []
    for 起点 in range(0, len(输入), 批大小):
        所有预测.append(模型(输入[起点 : 起点 + 批大小].to(设备)).cpu())
    归一化预测 = torch.cat(所有预测).numpy()
    return 反归一化标签(归一化预测, 归一化)


def 计算指标(预测: np.ndarray, 真值: np.ndarray) -> dict[str, float]:
    误差 = 预测 - 真值
    结果 = {
        "force_rmse_N": float(np.sqrt(np.mean(误差[:, :3] ** 2))),
        "torque_rmse_Nm": float(np.sqrt(np.mean(误差[:, 3:] ** 2))),
    }
    for 编号, 名称 in enumerate(轴名):
        结果[f"{名称}_rmse"] = float(np.sqrt(np.mean(误差[:, 编号] ** 2)))
    return 结果


def 选择画图点(样本数: int, 最多点数: int) -> np.ndarray:
    if 样本数 <= 最多点数:
        return np.arange(样本数)
    return np.linspace(0, 样本数 - 1, 最多点数, dtype=np.int64)


def 保存单模型图(
    模型名: str,
    预测: np.ndarray,
    真值: np.ndarray,
    时间: np.ndarray,
    BEM输出: np.ndarray,
    输出目录: Path,
    最多画图点: int,
) -> None:
    """为 NN 或 KAN 保存 12 张单轴图和 2 张六轴总览图。"""
    输出目录.mkdir(parents=True, exist_ok=True)
    索引 = 选择画图点(len(时间), 最多画图点)

    for i, 名称 in enumerate(残差名称):
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(时间[索引], 真值[索引, i], label="Ground truth", linewidth=0.8)
        ax.plot(时间[索引], 预测[索引, i], label=f"{model_display_name(模型名)} prediction", linewidth=0.8)
        ax.set(title=名称, xlabel="Time [s]")
        ax.grid(True)
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(输出目录 / f"{名称}.png", dpi=140)
        plt.close(fig)

    for i, 名称 in enumerate(总量名称):
        真实总量 = BEM输出[:, i] + 真值[:, i]
        预测总量 = BEM输出[:, i] + 预测[:, i]
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(时间[索引], 真实总量[索引], label="Ground truth", linewidth=0.8)
        ax.plot(时间[索引], 预测总量[索引], label=f"BEM + {model_display_name(模型名)}", linewidth=0.8)
        ax.plot(时间[索引], BEM输出[索引, i], label="BEM", linewidth=0.8)
        ax.set(title=名称, xlabel="Time [s]")
        ax.grid(True)
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(输出目录 / f"{名称}.png", dpi=140)
        plt.close(fig)

    保存六轴总览(
        模型名, 预测, 真值, 时间, BEM输出, 输出目录, 索引
    )


def model_display_name(模型名: str) -> str:
    return "NN" if 模型名.upper() == "NN" else "KAN"


def 保存六轴总览(
    模型名: str,
    预测: np.ndarray,
    真值: np.ndarray,
    时间: np.ndarray,
    BEM输出: np.ndarray,
    输出目录: Path,
    索引: np.ndarray,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for i, ax in enumerate(axes.flat):
        ax.plot(时间[索引], 真值[索引, i], label="Ground truth", linewidth=0.7)
        ax.plot(时间[索引], 预测[索引, i], label=f"{model_display_name(模型名)} prediction", linewidth=0.7)
        ax.set_title(残差名称[i])
        ax.grid(True)
    axes[0, 0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(输出目录 / "residual_overview.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for i, ax in enumerate(axes.flat):
        ax.plot(时间[索引], BEM输出[索引, i] + 真值[索引, i], label="Ground truth", linewidth=0.7)
        ax.plot(时间[索引], BEM输出[索引, i] + 预测[索引, i], label=f"BEM + {model_display_name(模型名)}", linewidth=0.7)
        ax.plot(时间[索引], BEM输出[索引, i], label="BEM", linewidth=0.7)
        ax.set_title(总量名称[i])
        ax.grid(True)
    axes[0, 0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(输出目录 / "total_overview.png", dpi=140)
    plt.close(fig)


def 保存NN_KAN对比图(
    NN预测值: np.ndarray,
    KAN预测值: np.ndarray,
    真值: np.ndarray,
    时间: np.ndarray,
    BEM输出: np.ndarray,
    输出目录: Path,
    最多画图点: int,
) -> None:
    """把 Ground truth、NN 和 KAN 直接放在同一张六轴图上。"""
    输出目录.mkdir(parents=True, exist_ok=True)
    索引 = 选择画图点(len(时间), 最多画图点)

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for i, ax in enumerate(axes.flat):
        ax.plot(时间[索引], 真值[索引, i], label="Ground truth", linewidth=0.8)
        ax.plot(时间[索引], NN预测值[索引, i], label="NN", linewidth=0.7)
        ax.plot(时间[索引], KAN预测值[索引, i], label="KAN", linewidth=0.7)
        ax.set_title(残差名称[i])
        ax.grid(True)
    axes[0, 0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(输出目录 / "residual_NN_vs_KAN.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for i, ax in enumerate(axes.flat):
        ax.plot(时间[索引], BEM输出[索引, i] + 真值[索引, i], label="Ground truth", linewidth=0.8)
        ax.plot(时间[索引], BEM输出[索引, i] + NN预测值[索引, i], label="BEM + NN", linewidth=0.7)
        ax.plot(时间[索引], BEM输出[索引, i] + KAN预测值[索引, i], label="BEM + KAN", linewidth=0.7)
        ax.plot(时间[索引], BEM输出[索引, i], label="BEM", linewidth=0.6)
        ax.set_title(总量名称[i])
        ax.grid(True)
    axes[0, 0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(输出目录 / "total_NN_vs_KAN.png", dpi=150)
    plt.close(fig)


def 获取flight_id(文件名: str) -> str:
    名称 = Path(文件名).stem.removeprefix("bem_")
    return 名称.rsplit("_seg_", 1)[0]


def 选择测试文件(
    测试目录: Path,
    官方测试列表: Path,
    全部segment: bool,
) -> tuple[list[Path], list[str]]:
    """
    默认只选 testset.txt 明确指定的 13 个 testcase。
    --all_segments 则选中 13 个 test flights 的全部 31 个 segment。
    """
    官方条目 = [
        行.strip() for 行 in 官方测试列表.read_text(encoding="utf-8").splitlines() if 行.strip()
    ]
    官方flight = sorted({条目.rsplit("_seg_", 1)[0] for 条目 in 官方条目})

    if 全部segment:
        文件 = sorted(测试目录.glob("bem_*_seg_*.csv"))
        文件 = [x for x in 文件 if 获取flight_id(x.name) in 官方flight]
    else:
        文件 = [测试目录 / f"bem_{条目}.csv" for 条目 in 官方条目]

    不存在 = [str(x) for x in 文件 if not x.is_file()]
    if 不存在:
        raise FileNotFoundError("以下 testcase 不在 test split 中：\n" + "\n".join(不存在))
    return 文件, 官方flight


def 验证划分(
    NN运行: Path,
    KAN运行: Path,
    测试目录: Path,
    划分清单: Path,
    官方flight: list[str],
    NN归一化: dict[str, np.ndarray],
    KAN归一化: dict,
) -> dict:
    """确认 NN 和 KAN 使用同一个 flight-disjoint split。"""
    NN设置 = yaml.safe_load((NN运行 / "settings.yaml").read_text(encoding="utf-8"))
    NN测试目录 = Path(NN设置["dir"]["test"]).resolve()
    当前测试目录 = 测试目录.resolve()
    if NN测试目录 != 当前测试目录:
        raise ValueError(f"NN test 目录不同：{NN测试目录} != {当前测试目录}")

    清单 = json.loads(划分清单.read_text(encoding="utf-8"))
    划分集合 = {key: set(value) for key, value in 清单["flights"].items()}
    if (划分集合["train"] & 划分集合["validation"] or
            划分集合["train"] & 划分集合["test"] or
            划分集合["validation"] & 划分集合["test"]):
        raise ValueError("划分中存在 flight 泄漏")
    if set(官方flight) != 划分集合["test"]:
        raise ValueError("split manifest 的 test flights 与 NN 官方 testset.txt 不一致")

    最大归一化差 = {}
    for key in ("input_mean", "input_std", "output_mean", "output_std"):
        最大归一化差[key] = float(
            np.max(np.abs(NN归一化[key] - np.asarray(KAN归一化[key])))
        )
    if max(最大归一化差.values()) > 1e-5:
        raise ValueError(f"NN 和 KAN 归一化参数不一致：{最大归一化差}")

    return {
        "same_test_directory": True,
        "flight_disjoint": True,
        "split_seed": 清单["seed"],
        "flight_counts": 清单["flight_counts"],
        "segment_counts": 清单["segment_counts"],
        "official_test_flights": 官方flight,
        "nn_test_dir": str(NN测试目录),
        "kan_data_root": str(当前测试目录.parent),
        "normalization_max_abs_diff": 最大归一化差,
        "nn_run": str(NN运行.resolve()),
        "kan_run": str(KAN运行.resolve()),
    }


def 保存预测CSV(
    文件: Path,
    时间: np.ndarray,
    真值: np.ndarray,
    BEM输出: np.ndarray,
    NN预测值: np.ndarray,
    KAN预测值: np.ndarray,
) -> None:
    数据 = {"time": 时间}
    for i, 名称 in enumerate(轴名):
        数据[f"{i}_{名称}_ground_truth_residual"] = 真值[:, i]
        数据[f"{i}_{名称}_bem"] = BEM输出[:, i]
        数据[f"{i}_{名称}_nn_residual"] = NN预测值[:, i]
        数据[f"{i}_{名称}_kan_residual"] = KAN预测值[:, i]
    pd.DataFrame(数据).to_csv(文件, index=False)


def 主流程(参数: argparse.Namespace) -> Path:
    NN运行 = 参数.nn_run.resolve()
    KAN运行 = 参数.kan_run.resolve()
    测试目录 = 参数.test_root.resolve()

    if 参数.output_dir is None:
        输出目录 = 参数.output_root / datetime.now().strftime("%Y%m%d-%H%M%S")
    else:
        输出目录 = 参数.output_dir
    输出目录.mkdir(parents=True, exist_ok=False)

    # TensorFlow 按需申请显存，避免抢占 KAN 所需的全部 GPU 显存。
    for GPU in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(GPU, True)
        except RuntimeError:
            pass

    设备 = "cuda" if torch.cuda.is_available() else "cpu"
    print("推理设备：", 设备)
    if 设备 == "cuda":
        print("GPU：", torch.cuda.get_device_name(0))

    测试文件, 官方flight = 选择测试文件(
        测试目录, 参数.testset, 参数.all_segments
    )
    if 参数.limit is not None:
        测试文件 = 测试文件[: 参数.limit]

    NN归一化参数 = 读取NN归一化(NN运行)
    KAN归一化参数 = 读取KAN归一化(KAN运行)
    划分验证 = 验证划分(
        NN运行,
        KAN运行,
        测试目录,
        参数.split_manifest,
        官方flight,
        NN归一化参数,
        KAN归一化参数,
    )
    划分验证["visualized_segments"] = [x.name for x in 测试文件]
    (输出目录 / "split_verification.json").write_text(
        json.dumps(划分验证, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"划分验证通过：train={划分验证['flight_counts']['train']} flights, "
        f"validation={划分验证['flight_counts']['validation']} flights, "
        f"test={划分验证['flight_counts']['test']} flights"
    )
    print(f"本次生成 {len(测试文件)} 个 segment 的图，输出：{输出目录}")

    NN推理函数 = 加载NN(NN运行)
    KAN模型, KAN检查点 = 加载KAN(KAN运行, 设备)
    划分验证["kan_checkpoint_epoch"] = int(KAN检查点["epoch"])
    (输出目录 / "split_verification.json").write_text(
        json.dumps(划分验证, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    汇总记录 = []
    for 测试文件 in tqdm(测试文件, desc="逐个 test segment 推理并画图"):
        flight_id = 获取flight_id(测试文件.name)
        segment目录 = 输出目录 / f"flight_{flight_id}" / 测试文件.stem
        segment目录.mkdir(parents=True, exist_ok=True)

        原始输入, 真值, 时间, BEM输出 = 制作原始窗口(测试文件)
        NN预测值 = NN预测(NN推理函数, 原始输入, NN归一化参数, 参数.nn_batch_size)
        KAN预测值 = KAN预测(
            KAN模型, 原始输入, KAN归一化参数, 设备, 参数.kan_batch_size
        )

        NN指标 = 计算指标(NN预测值, 真值)
        KAN指标 = 计算指标(KAN预测值, 真值)
        segment指标 = {
            "flight_id": flight_id,
            "segment": 测试文件.name,
            "samples": len(真值),
            "start_time_s": float(时间[0]),
            "end_time_s": float(时间[-1]),
            "NN": NN指标,
            "KAN": KAN指标,
        }
        (segment目录 / "metrics.json").write_text(
            json.dumps(segment指标, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        保存单模型图("NN", NN预测值, 真值, 时间, BEM输出, segment目录 / "NN", 参数.max_plot_points)
        保存单模型图("KAN", KAN预测值, 真值, 时间, BEM输出, segment目录 / "KAN", 参数.max_plot_points)
        保存NN_KAN对比图(
            NN预测值, KAN预测值, 真值, 时间, BEM输出, segment目录 / "NN_vs_KAN", 参数.max_plot_points
        )
        if 参数.save_csv:
            保存预测CSV(segment目录 / "predictions.csv", 时间, 真值, BEM输出, NN预测值, KAN预测值)

        for 模型名, 指标 in (("NN", NN指标), ("KAN", KAN指标)):
            汇总记录.append(
                {
                    "flight_id": flight_id,
                    "segment": 测试文件.name,
                    "model": 模型名,
                    "samples": len(真值),
                    **指标,
                }
            )
        pd.DataFrame(汇总记录).to_csv(输出目录 / "metrics_summary.csv", index=False)

    print("\n全部完成。")
    print("结果目录：", 输出目录)
    print("指标汇总：", 输出目录 / "metrics_summary.csv")
    return 输出目录


def 解析参数() -> argparse.Namespace:
    解析器 = argparse.ArgumentParser(description="批量展示每个 test flight 的 NN/KAN 结果")
    解析器.add_argument("--nn_run", type=Path, default=默认NN运行)
    解析器.add_argument("--kan_run", type=Path, default=默认KAN运行, help="KAN 训练运行目录")
    解析器.add_argument("--test_root", type=Path, default=默认测试目录)
    解析器.add_argument("--split_manifest", type=Path, default=默认划分清单)
    解析器.add_argument("--testset", type=Path, default=默认官方测试列表)
    解析器.add_argument("--output_root", type=Path, default=默认输出根目录)
    解析器.add_argument("--output_dir", type=Path, help="可选：指定一个新的输出目录")
    解析器.add_argument(
        "--all_segments",
        action="store_true",
        help="画 13 个 test flight 的全部 31 个 segment，默认只画 13 个官方 testcase",
    )
    解析器.add_argument("--save_csv", action="store_true", help="额外保存逐点预测 CSV")
    解析器.add_argument("--nn_batch_size", type=int, default=8192)
    解析器.add_argument("--kan_batch_size", type=int, default=4096)
    解析器.add_argument("--max_plot_points", type=int, default=50000)
    解析器.add_argument("--limit", type=int, help="只处理前 N 个 segment，用于快速测试")
    return 解析器.parse_args()


if __name__ == "__main__":
    主流程(解析参数())
