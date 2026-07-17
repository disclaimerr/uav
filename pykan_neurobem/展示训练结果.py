"""
只加载已经训练好的 NeuroBEM PyKAN 模型并展示结果，不会重新训练。

示例：

    cd /root/neurobem/Python
    conda run --no-capture-output -n kan_uav \
      python pykan_neurobem/展示训练结果.py \
      --run_dir /root/autodl-tmp/neurobem/pykan_python_runs/TIMESTAMP

指定另一个 test segment：

    conda run --no-capture-output -n kan_uav \
      python pykan_neurobem/展示训练结果.py \
      --run_dir /root/autodl-tmp/neurobem/pykan_python_runs/TIMESTAMP \
      --segment bem_2021-02-18-17-19-08_seg_1.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

# 直接执行本文件时，将 /root/neurobem/Python 加入模块搜索路径。
项目代码目录 = Path(__file__).resolve().parent.parent
if str(项目代码目录) not in sys.path:
    sys.path.insert(0, str(项目代码目录))

# 复用训练文件中的模型、窗口和绘图定义，但不会调用主流程或训练函数。
from pykan_neurobem.NeuroBEM_PyKAN_完整流程 import (
    保存效果图和CSV,
    反归一化标签,
    制作历史窗口,
    分批预测,
    数据根目录,
    查找CSV,
    从检查点创建模型,
)


默认展示片段 = "bem_2021-02-23-10-48-03_seg_2.csv"


def 找到测试片段(文件名: str) -> Path:
    """只允许选择当前 full test split 中的文件。"""
    test目录 = 数据根目录 / "test"
    test文件 = {路径.name: 路径 for 路径 in 查找CSV(test目录)}

    if 文件名 not in test文件:
        示例 = "\n  ".join(sorted(test文件)[:10])
        raise ValueError(
            f"{文件名} 不属于当前 test split。\n"
            f"可以选择的文件示例：\n  {示例}"
        )
    return test文件[文件名]


def 展示结果(
    run目录: Path,
    segment文件名: str,
    批大小: int,
    输出目录: Path | None,
) -> Path:
    """加载最佳模型，对一个 test segment 推理并画图。"""
    run目录 = run目录.resolve()
    归一化文件 = run目录 / "normalization.json"
    模型文件 = run目录 / "双头" / "best_model.pt"
    指标文件 = run目录 / "双头" / "test_metrics.json"

    if not 归一化文件.is_file():
        raise FileNotFoundError(f"找不到归一化参数：{归一化文件}")
    if not 模型文件.is_file():
        raise FileNotFoundError(f"找不到最佳模型：{模型文件}")

    归一化参数 = json.loads(归一化文件.read_text(encoding="utf-8"))
    展示文件 = 找到测试片段(segment文件名)
    设备 = "cuda" if torch.cuda.is_available() else "cpu"

    print("设备：", 设备)
    print("已有模型：", 模型文件)
    print("展示数据：", 展示文件)
    if 指标文件.is_file():
        完整测试指标 = json.loads(指标文件.read_text(encoding="utf-8"))
        print("\n训练结束时保存的完整 test 指标：")
        print(json.dumps(完整测试指标, indent=2, ensure_ascii=False))

    # None 表示完整读取这个连续 segment，不抽样也不打乱。
    输入, 标签, 信息 = 制作历史窗口(
        [展示文件], 归一化参数, 最多样本数=None, 包含绘图信息=True
    )

    检查点 = torch.load(模型文件, map_location=设备, weights_only=False)
    if 检查点.get("architecture") != "TCN共享双头":
        raise ValueError("该 checkpoint 不是精简后的 TCN共享双头 KAN")
    模型 = 从检查点创建模型(检查点, 设备)
    模型.eval()

    with torch.no_grad():
        预测归一化 = 分批预测(模型, 输入, 设备, 批大小).numpy()

    预测 = 反归一化标签(预测归一化, 归一化参数)
    真实值 = 反归一化标签(标签.numpy(), 归一化参数)

    if 输出目录 is None:
        输出目录 = run目录 / "双头" / "result_display" / 展示文件.stem
    输出目录.mkdir(parents=True, exist_ok=True)
    保存效果图和CSV(预测, 真实值, 信息, 输出目录)

    展示说明 = {
        "run_dir": str(run目录),
        "architecture": "TCN共享双头",
        "checkpoint_epoch": int(检查点["epoch"]),
        "test_segment": 展示文件.name,
        "samples": len(输入),
        "start_time_s": float(信息[0, 0]),
        "end_time_s": float(信息[-1, 0]),
    }
    (输出目录 / "display_info.json").write_text(
        json.dumps(展示说明, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n展示完成：")
    print(json.dumps(展示说明, indent=2, ensure_ascii=False))
    print("总览图：", 输出目录 / "test_overview.png")
    return 输出目录


if __name__ == "__main__":
    解析器 = argparse.ArgumentParser(description="加载已训练模型并展示 test segment")
    解析器.add_argument("--run_dir", type=Path, required=True, help="已有训练运行目录")
    解析器.add_argument(
        "--segment", default=默认展示片段, help="full test split 中的 CSV 文件名"
    )
    解析器.add_argument("--batch_size", type=int, default=4096, help="推理批大小")
    解析器.add_argument("--output_dir", type=Path, help="可选的自定义输出目录")
    参数 = 解析器.parse_args()

    展示结果(
        参数.run_dir,
        参数.segment,
        参数.batch_size,
        参数.output_dir,
    )
