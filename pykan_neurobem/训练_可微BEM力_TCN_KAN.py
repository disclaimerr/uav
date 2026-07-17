"""
可微 BEM-Force + TCN-KAN 训练脚本

核心结构：

    未归一化的 20×10 物理历史输入
          ├── 冻结 Torch BEM（只计算 Force）──→ F_bem
          └── 模型内归一化 → TCN → 共享 KAN
                                      ├──→ ΔF_kan
                                      └──→ Torque_kan（完整力矩）

    最终输出 y = [F_bem + ΔF_kan, Torque_kan]

BEM 的物理常数和积分节点用 register_buffer 保存，不会被优化器更新。
模型同时返回 BEM 中间量，便于以后在 `计算物理损失` 中增加新约束。

快速检查：

    conda run --no-capture-output -n kan_uav \
      python pykan_neurobem/训练_可微BEM力_TCN_KAN.py --quick

正式训练：

    conda run --no-capture-output -n kan_uav \
      python pykan_neurobem/训练_可微BEM力_TCN_KAN.py \
      --epochs 50 --batch_size 512 --physics_weight 0

说明：

1. Torque 不使用 C++ BEM Torque，标签由完整刚体方程
   I*omega_dot + omega×(I*omega) 生成。
2. 默认 physics_weight=0，因为示例 Newton-Euler loss 和监督标签同源，
   重复加权不会带来新信息。以后可直接修改 `计算物理损失`。
3. Torch BEM 使用固定 Gauss-Legendre 积分和固定次数 Newton 求根，
   目的是进入 PyTorch forward 与计算图，而不是位级复制 GSL 的自适应积分路径。
"""

from __future__ import annotations

import argparse
import json
import math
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
输出根目录 = Path("/root/autodl-tmp/neurobem/physics_kan_runs")

随机种子 = 42
历史长度 = 20
正式训练轮数 = 50
正式批大小 = 512
学习率 = 1e-3
最小学习率 = 1e-5
余弦首周期 = 10
余弦周期倍率 = 2
早停耐心 = 8
早停最小改善 = 1e-4

无人机质量 = 0.752
无人机惯量 = [0.00252, 0.00214, 0.00436]

# 数据 loss 在无量纲空间内计算。Fz 保留原 NeuroBEM 的3倍权重。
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
# 2. 数据和物理标签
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


def 根据观测计算完整物理量(数据: pd.DataFrame) -> np.ndarray:
    """
    直接由刚体方程构造完整 y，不读取 BEM Torque：

        F = m * a_body
        Torque = I * omega_dot + omega × (I * omega)
    """
    线加速度 = 数据[["acc x", "acc y", "acc z"]].to_numpy(np.float64)
    角加速度 = 数据[["ang acc x", "ang acc y", "ang acc z"]].to_numpy(np.float64)
    角速度 = 数据[["ang vel x", "ang vel y", "ang vel z"]].to_numpy(np.float64)
    惯量 = np.asarray(无人机惯量, dtype=np.float64)

    force = 无人机质量 * 线加速度
    torque = 惯量 * 角加速度 + np.cross(角速度, 惯量 * 角速度)
    return np.concatenate([force, torque], axis=1)


class 运行统计:
    """通过 sum/square_sum 累计多个 CSV，避免为统计量拼接整个数据集。"""

    def __init__(self, 维度: int):
        self.sum = np.zeros(维度, dtype=np.float64)
        self.square_sum = np.zeros(维度, dtype=np.float64)
        self.count = 0

    def 更新(self, x: np.ndarray) -> None:
        self.sum += x.sum(axis=0)
        self.square_sum += np.square(x).sum(axis=0)
        self.count += len(x)

    def 结果(self) -> tuple[np.ndarray, np.ndarray]:
        mean = self.sum / self.count
        std = np.sqrt(np.maximum(self.square_sum / self.count - np.square(mean), 1e-12))
        return mean, std


def 计算训练集统计(训练文件: list[Path]) -> dict:
    """
    计算三组统计量：

    - KAN 的 10 维输入归一化参数。
    - Force head 的输出尺度：使用原 residual force 的 mean/std。
    - Torque head 的输出尺度：使用完整刚体 torque 的 mean/std。
    """
    输入统计 = 运行统计(10)
    force修正统计 = 运行统计(3)
    torque统计 = 运行统计(3)

    for 文件 in tqdm(训练文件, desc="计算训练集统计"):
        数据 = 读取CSV(文件)
        输入统计.更新(数据[输入列名].to_numpy(np.float64))
        force修正统计.更新(
            数据[["residual_fx", "residual_fy", "residual_fz"]].to_numpy(np.float64)
        )
        torque统计.更新(根据观测计算完整物理量(数据)[:, 3:])

    input_mean, input_std = 输入统计.结果()
    force_mean, force_std = force修正统计.结果()
    torque_mean, torque_std = torque统计.结果()
    output_mean = np.concatenate([force_mean, torque_mean])
    output_scale = np.concatenate([force_std, torque_std])

    return {
        "input_mean": input_mean.tolist(),
        "input_std": input_std.tolist(),
        "head_output_mean": output_mean.tolist(),
        "head_output_scale": output_scale.tolist(),
        "loss_scale": output_scale.tolist(),
        "target_definition": [
            "mass * body_linear_acceleration",
            "I * body_angular_acceleration + omega cross (I * omega)",
        ],
    }


def 制作历史窗口(
    文件列表: list[Path],
    最多样本数: int | None = None,
    保留时间: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray | None]:
    """
    返回：

    - 未归一化历史输入 [N, 20, 10]。
    - 完整物理标签 [N, 6]。
    - 最后一帧观测 [ang_acc(3), linear_acc(3)]，供 physics loss 使用。
    - 可选时间轴。
    """
    所有输入: list[np.ndarray] = []
    所有标签: list[np.ndarray] = []
    所有观测: list[np.ndarray] = []
    所有时间: list[np.ndarray] = []

    for 文件 in tqdm(文件列表, desc="制作物理历史窗口"):
        数据 = 读取CSV(文件)
        raw_input = 数据[输入列名].to_numpy(np.float32)
        total_y = 根据观测计算完整物理量(数据).astype(np.float32)
        observation = 数据[观测列名].to_numpy(np.float32)

        end = np.arange(历史长度 - 1, len(数据))
        window_index = end[:, None] - np.arange(历史长度 - 1, -1, -1)[None, :]
        所有输入.append(raw_input[window_index])
        所有标签.append(total_y[end])
        所有观测.append(observation[end])
        if 保留时间:
            所有时间.append(数据["t"].to_numpy(np.float32)[end])

    x = np.concatenate(所有输入).astype(np.float32)
    y = np.concatenate(所有标签).astype(np.float32)
    obs = np.concatenate(所有观测).astype(np.float32)
    time = np.concatenate(所有时间) if 保留时间 else None

    if 最多样本数 is not None and len(x) > 最多样本数:
        index = np.random.default_rng(随机种子).choice(
            len(x), 最多样本数, replace=False
        )
        x, y, obs = x[index], y[index], obs[index]
        if time is not None:
            time = time[index]

    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(obs), time


# =============================================================================
# 3. forward 内的冻结 Torch BEM Force
# =============================================================================

class 冻结可微BEM力(torch.nn.Module):
    """
    将官方 C++ BEM 的 Force 主链路改写成批量 Torch 运算。

    注意：
    - 只返回 Force，不计算也不使用 BEM Torque。
    - 没有 nn.Parameter，物理常数不会被 optimizer 更新。
    - 积分采用固定 Gauss-Legendre 节点，便于 GPU 批量计算。
    """

    def __init__(self, radial_points: int = 6, azimuth_points: int = 12, newton_steps: int = 6):
        super().__init__()
        self.rho = 1.204
        self.R = 5.1 * 2.54 / 2 * 1e-2
        self.area = math.pi * self.R**2
        self.blades = 3.0
        self.theta0 = math.radians(21.77)
        self.theta1 = math.radians(-11.0)
        self.chord_inner = 1.7e-2
        self.chord_outer = 0.7e-2
        self.cl = 15.24214
        self.cd = 13.54894
        self.newton_steps = newton_steps

        # Quadcopter 参数，与 simulator/include/params.h 保持一致。
        self.body_cxy = 1.0
        self.body_cz = 1.0
        self.body_ax = 0.06 * 0.09
        self.body_ay = 0.10 * 0.09
        self.body_az = 0.10 * 0.06

        offsets = torch.tensor(
            [
                [-0.078, 0.100, 0.027],
                [0.078, 0.100, 0.027],
                [-0.078, -0.100, 0.027],
                [0.078, -0.100, 0.027],
            ],
            dtype=torch.float32,
        )
        cw_sign = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float32)
        self.register_buffer("motor_offsets_frd", offsets)
        self.register_buffer("cw_sign", cw_sign)

        r_node, r_weight = np.polynomial.legendre.leggauss(radial_points)
        p_node, p_weight = np.polynomial.legendre.leggauss(azimuth_points)
        # [-1,1] -> [0,R] / [0,2pi]
        r_node = (r_node + 1.0) * self.R / 2.0
        r_weight = r_weight * self.R / 2.0
        p_node = (p_node + 1.0) * math.pi
        p_weight = p_weight * math.pi
        self.register_buffer("r_node", torch.tensor(r_node, dtype=torch.float32))
        self.register_buffer("r_weight", torch.tensor(r_weight, dtype=torch.float32))
        self.register_buffer("psi_node", torch.tensor(p_node, dtype=torch.float32))
        self.register_buffer("psi_weight", torch.tensor(p_weight, dtype=torch.float32))

    def _integrate(
        self,
        omega: torch.Tensor,
        vver: torch.Tensor,
        mu: torch.Tensor,
        induced: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """在 a0=a1s=b1s=K=0 时积分单桨 thrust 和 horizontal force。"""
        r = self.r_node.view(1, 1, -1, 1)
        psi = self.psi_node.view(1, 1, 1, -1)
        wr = self.r_weight.view(1, 1, -1, 1)
        wp = self.psi_weight.view(1, 1, 1, -1)

        om = omega[..., None, None]
        vv = vver[..., None, None]
        advance = mu[..., None, None]
        vi = induced[..., None, None]

        sin_psi = torch.sin(psi)
        ut = om * (r + self.R * advance * sin_psi)
        up = vv - vi
        phi = torch.atan2(up, ut)
        alpha = self.theta0 + self.theta1 * r / self.R + phi
        cl = self.cl * torch.sin(alpha) * torch.cos(alpha)
        cd = self.cd * torch.sin(alpha).square()
        chord = self.chord_inner + r / self.R * (self.chord_outer - self.chord_inner)

        speed2 = ut.square() + up.square()
        lift = speed2 * cl * chord
        drag = speed2 * cd * chord
        thrust_density = lift * torch.cos(phi) + drag * torch.sin(phi)
        horizontal_density = sin_psi * (-lift * torch.sin(phi) + drag * torch.cos(phi))
        factor = self.blades * self.rho / (4.0 * math.pi)
        weight = wr * wp
        thrust = factor * (thrust_density * weight).sum(dim=(-2, -1))
        hforce = factor * (horizontal_density * weight).sum(dim=(-2, -1))
        return thrust, hforce

    def _root_function(
        self,
        omega: torch.Tensor,
        vhor: torch.Tensor,
        vver: torch.Tensor,
        mu: torch.Tensor,
        induced: torch.Tensor,
    ) -> torch.Tensor:
        thrust, _ = self._integrate(omega, vver, mu, induced)
        momentum = (
            2.0
            * self.rho
            * self.area
            * induced
            * torch.sqrt(vhor.square() + (vver - induced).square() + 1e-12)
        )
        return thrust - momentum

    def _solve_induced(
        self,
        omega: torch.Tensor,
        vhor: torch.Tensor,
        vver: torch.Tensor,
        mu: torch.Tensor,
    ) -> torch.Tensor:
        """
        固定次数 Newton 迭代。数值导数仍由 Torch 运算组成，
        因此没有把 BEM 从计算图中切断。
        """
        induced = torch.clamp(0.08 * omega * self.R, 0.1, 15.0)
        derivative_eps = 2e-2
        for _ in range(self.newton_steps):
            value = self._root_function(omega, vhor, vver, mu, induced)
            value_plus = self._root_function(
                omega, vhor, vver, mu, induced + derivative_eps
            )
            value_minus = self._root_function(
                omega, vhor, vver, mu, induced - derivative_eps
            )
            derivative = (value_plus - value_minus) / (2.0 * derivative_eps)
            safe_derivative = torch.where(
                derivative.abs() > 1e-5,
                derivative,
                torch.full_like(derivative, -1e-5),
            )
            step = torch.clamp(value / safe_derivative, -4.0, 4.0)
            induced = torch.clamp(induced - step, -20.0, 30.0)
        return torch.where(omega.abs() < 10.0, torch.zeros_like(induced), induced)

    @staticmethod
    def _powers(x: torch.Tensor) -> list[torch.Tensor]:
        result = [torch.ones_like(x)]
        for _ in range(6):
            result.append(result[-1] * x)
        return result

    def _flapping(
        self,
        omega: torch.Tensor,
        mu_value: torch.Tensor,
        induced: torch.Tensor,
        shaft_alpha: torch.Tensor,
        p: torch.Tensor,
        q: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """C++ 版 Maple 预生成公式的批量 Torch 改写。"""
        O = self._powers(omega)
        M = self._powers(mu_value)

        common_denominator = (
            -4.377059028e8
            - 1.147609987e-7 * O[4] * M[2]
            + 7.650732720e-8 * O[4] * M[4]
            + 1.135865755e-14 * O[6] * M[4]
            - 2.999395520e-14 * O[6]
            - 2.020271601e-7 * O[4]
            - 64.98399099 * O[2]
        )

        a0_numerator = (
            17860.69768
            - 9.085245727e-8 * O[3] * M[1] * q
            + 5.075429983e-14 * O[5] * M[2] * induced
            - 1.201149295e-15 * O[5] * M[3] * p
            - 3.287355978e-15 * O[6] * shaft_alpha * M[3]
            - 8.012930184e-15 * O[6] * shaft_alpha * M[1]
            + 1.011494156e-15 * O[6] * shaft_alpha * M[5]
            - 8.680285403 * O[1] * M[1] * p
            - 17.36057081 * O[2] * shaft_alpha * M[1]
            + 1.517241217e-15 * O[5] * M[5] * p
            - 5.958332683e-15 * O[5] * M[1] * p
            - 1.561670740e-14 * O[5] * M[4] * induced
            - 3.121900413e-12 * O[4] * M[4]
            + 1.237136043e-13 * O[5] * induced
            - 3.157428176e-15 * O[6] * M[2]
            + 6.274197178e-16 * O[6] * M[6]
            - 2.031302206e-16 * O[6] * M[4]
            + 268.0341334 * O[1] * induced
            - 3.589529587 * O[2] * M[2]
            - 1.902162223e-15 * O[6]
            + 8.243768249e-12 * O[4]
            - 4.121166794 * O[2]
        )
        # a0 的 C++ 分母有几个末位系数不同，单独保留。
        a0_denominator = (
            -4.377059028e8
            - 1.147609987e-7 * O[4] * M[2]
            + 7.650732730e-8 * O[4] * M[4]
            + 1.135865755e-14 * O[6] * M[4]
            - 2.999395522e-14 * O[6]
            - 2.020271598e-7 * O[4]
            - 64.98399099 * O[2]
        )
        a0 = a0_numerator / a0_denominator

        a1_inside = (
            0.4564908655 * O[5] * M[3]
            + 0.7417976561 * O[5] * M[1]
            + 4.491002632e7 * O[2] * q
            + 0.9648437489 * O[4] * p
            + 1.559168274e10 * O[1] * M[1]
            - 58779.37391 * O[3] * M[3]
            + 1.398833618e6 * O[3] * M[1]
            + 6.498797591e6 * O[2] * p
            + 3.024957887e14 * q
            - 15.43924657 * O[4] * M[3] * induced
            - 3.578285830e6 * O[2] * M[2] * p
            + 6.499534432e7 * O[2] * M[1] * induced
            - 25.08877564 * O[4] * M[1] * induced
            - 1.039925259e8 * O[2] * M[3] * induced
            + O[5] * shaft_alpha * M[4]
            + 1.625000001 * O[5] * shaft_alpha * M[2]
            + 0.5937500002 * O[4] * M[2] * p
            + 6.735595891e6 * O[3] * shaft_alpha * M[4]
            - 4.209748462e6 * O[3] * shaft_alpha * M[2]
        )
        a1s = 4.543463022e-14 * a1_inside * O[1] / common_denominator

        b1_inside = (
            14.44639117 * O[4] * q
            + 0.6202900305 * O[5] * M[5]
            + 1.177725817e17 * M[1] * induced
            - 1.208793256 * O[5] * M[3]
            - 1.157259683 * O[5] * M[1]
            + 9.730505319e7 * O[2] * q
            - 3.482171723e15 * O[1] * M[1]
            - 3086.424696 * O[3] * M[3]
            - 5.169754829e8 * O[3] * M[1]
            - 6.724278493e8 * O[2] * p
            - 5.988003267e7 * O[2] * M[2] * q
            + 1.500000041 * O[4] * M[4] * p
            - 8.890086873 * O[4] * M[2] * q
            - 7.628130118e15 * O[1] * shaft_alpha * M[2]
            - 4.529202255e15 * p
            - 15.43924687 * O[4] * M[3] * induced
            + 1.748510208e10 * O[2] * M[1] * induced
            + 75.26632912 * O[4] * M[1] * induced
            + 0.9999999999 * O[5] * shaft_alpha * M[4]
            - 4.875000134 * O[5] * shaft_alpha * M[2]
            - 3.625000097 * O[4] * M[2] * p
            - 1.132510062e9 * O[3] * shaft_alpha * M[2]
        )
        b1s = 3.034482349e-15 * O[1] * b1_inside / common_denominator
        return a0, a1s, b1s

    def forward(self, last_physical_input: torch.Tensor) -> dict[str, torch.Tensor]:
        # 输入是 FLU，官方 BEM 内部使用 FRD。
        rate_flu = last_physical_input[:, 0:3]
        velocity_flu = last_physical_input[:, 3:6]
        omega = last_physical_input[:, 6:10].clamp_min(0.0)
        sign_change = last_physical_input.new_tensor([1.0, -1.0, -1.0])
        rate_frd = rate_flu * sign_change
        velocity_frd = velocity_flu * sign_change

        rate_per_motor = rate_frd[:, None, :].expand(-1, 4, -1)
        offset = self.motor_offsets_frd[None, :, :]
        motor_velocity = velocity_frd[:, None, :] + torch.linalg.cross(
            rate_per_motor, offset, dim=-1
        )
        vhor = torch.sqrt(motor_velocity[..., 0].square() + motor_velocity[..., 1].square() + 1e-12)
        vver = motor_velocity[..., 2]
        mu = torch.where(
            omega.abs() < 1.0,
            torch.zeros_like(omega),
            vhor / (omega * self.R + 1e-12),
        )
        shaft_alpha = torch.where(
            vver.abs() < 1e-6,
            torch.zeros_like(vver),
            torch.atan2(vver, vhor),
        )
        induced = self._solve_induced(omega, vhor, vver, mu)
        thrust, hforce = self._integrate(omega, vver, mu, induced)

        p = rate_frd[:, 0:1].expand(-1, 4)
        q = rate_frd[:, 1:2].expand(-1, 4)
        a0, a1s, b1s = self._flapping(omega, mu, induced, shaft_alpha, p, q)

        local_x = -(hforce + torch.sin(a1s) * thrust)
        local_y = self.cw_sign[None, :] * torch.sin(b1s) * thrust
        local_z = -thrust * torch.cos(a0)
        angle = torch.atan2(motor_velocity[..., 1], motor_velocity[..., 0])
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        force_x = cos_a * local_x - sin_a * local_y
        force_y = sin_a * local_x + cos_a * local_y
        force_z = local_z
        propeller_force_frd = torch.stack([force_x, force_y, force_z], dim=-1).sum(dim=1)

        speed = torch.linalg.vector_norm(velocity_frd, dim=1, keepdim=True)
        body_drag_frd = -0.5 * self.rho * velocity_frd * speed
        body_drag_frd = body_drag_frd * velocity_frd.new_tensor(
            [self.body_cxy * self.body_ax, self.body_cxy * self.body_ay, self.body_cz * self.body_az]
        )
        total_force_frd = propeller_force_frd + body_drag_frd
        total_force_flu = total_force_frd * sign_change

        return {
            "force": total_force_flu,
            "thrust_per_rotor": thrust,
            "horizontal_force_per_rotor": hforce,
            "induced_velocity": induced,
            "advance_ratio": mu,
            "coning_angle": a0,
            "longitudinal_flapping": a1s,
            "lateral_flapping": b1s,
        }


# =============================================================================
# 4. TCN + KAN 混合模型
# =============================================================================

class 物理混合KAN(torch.nn.Module):
    def __init__(self, 统计量: dict, 设备: str):
        super().__init__()
        self.bem_force = 冻结可微BEM力()
        self.register_buffer(
            "input_mean", torch.tensor(统计量["input_mean"], dtype=torch.float32)
        )
        self.register_buffer(
            "input_std", torch.tensor(统计量["input_std"], dtype=torch.float32)
        )
        self.register_buffer(
            "head_output_mean",
            torch.tensor(统计量["head_output_mean"], dtype=torch.float32),
        )
        self.register_buffer(
            "head_output_scale",
            torch.tensor(统计量["head_output_scale"], dtype=torch.float32),
        )

        self.tcn = torch.nn.Sequential(
            torch.nn.Conv1d(10, 32, kernel_size=7, padding=3),
            torch.nn.LeakyReLU(0.2),
            torch.nn.Conv1d(32, 10, kernel_size=5, padding=2),
        )
        self.tcn_activation = torch.nn.LeakyReLU(0.2)
        common = dict(
            grid=3,
            k=3,
            device=设备,
            symbolic_enabled=False,
            auto_save=False,
            save_act=False,
        )
        self.shared_kan = KAN(width=[200, 128], seed=随机种子, **common)
        self.force_head = KAN(width=[128, 64, 3], seed=随机种子 + 1, **common)
        self.torque_head = KAN(width=[128, 64, 3], seed=随机种子 + 2, **common)

        # symbolic_enabled=False 时 PyKAN 仍会把 symbolic affine 标记为可训练；
        # 这些参数不参与前向，显式冻结，避免进入 optimizer。
        for name, parameter in self.named_parameters():
            if "symbolic_fun" in name:
                parameter.requires_grad_(False)

    def forward(self, x_physical: torch.Tensor) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        bem_state = self.bem_force(x_physical[:, -1, :])

        normalized = (x_physical - self.input_mean) / self.input_std
        sequence = normalized.permute(0, 2, 1)
        feature = self.tcn_activation(self.tcn(sequence) + sequence)
        flat = feature.permute(0, 2, 1).reshape(len(x_physical), -1)
        shared = self.shared_kan(flat)

        force_normalized = self.force_head(shared)
        torque_normalized = self.torque_head(shared)
        delta_force = (
            force_normalized * self.head_output_scale[:3] + self.head_output_mean[:3]
        )
        total_torque = (
            torque_normalized * self.head_output_scale[3:] + self.head_output_mean[3:]
        )
        total_force = bem_state["force"] + delta_force
        total_y = torch.cat([total_force, total_torque], dim=1)
        return {
            "y": total_y,
            "force": total_force,
            "torque": total_torque,
            "bem_force": bem_state["force"],
            "kan_delta_force": delta_force,
            "bem_state": bem_state,
        }


# =============================================================================
# 5. Loss：这里是以后增加新物理约束的主入口
# =============================================================================

def 计算数据损失(
    预测y: torch.Tensor,
    真实y: torch.Tensor,
    损失尺度: torch.Tensor,
    轴权重: torch.Tensor,
) -> torch.Tensor:
    无量纲误差 = (预测y - 真实y) / 损失尺度
    return (无量纲误差.square() * 轴权重).sum(dim=1).mean()


def 计算物理损失(
    模型结果: dict,
    x_physical: torch.Tensor,
    观测: torch.Tensor,
    损失尺度: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    示例 Newton-Euler loss。

    以后可在此处使用：
    - 模型结果["bem_state"]["induced_velocity"]
    - 模型结果["bem_state"]["thrust_per_rotor"]
    - 模型结果["kan_delta_force"]
    - 完整 y、时序差分或其他物理量

    当前这个示例与监督标签同源，所以命令行默认 physics_weight=0。
    """
    angular_acc = 观测[:, 0:3]
    linear_acc = 观测[:, 3:6]
    angular_velocity = x_physical[:, -1, 0:3]
    inertia = x_physical.new_tensor(无人机惯量)

    force_equation = 无人机质量 * linear_acc
    torque_equation = inertia * angular_acc + torch.linalg.cross(
        angular_velocity, inertia * angular_velocity, dim=1
    )
    force_loss = (((模型结果["force"] - force_equation) / 损失尺度[:3]).square()).mean()
    torque_loss = (((模型结果["torque"] - torque_equation) / 损失尺度[3:]).square()).mean()
    total = force_loss + torque_loss
    return total, {"physics_force": force_loss, "physics_torque": torque_loss}


# =============================================================================
# 6. 训练、验证和测试
# =============================================================================

def 创建模型(统计量: dict, 设备: str) -> 物理混合KAN:
    return 物理混合KAN(统计量, 设备).to(设备)


@torch.no_grad()
def 评估(
    模型: 物理混合KAN,
    x: torch.Tensor,
    y: torch.Tensor,
    obs: torch.Tensor,
    设备: str,
    批大小: int,
    损失尺度: torch.Tensor,
    轴权重: torch.Tensor,
    physics_weight: float,
    保留预测: bool = False,
) -> tuple[dict[str, float], torch.Tensor | None]:
    模型.eval()
    totals = {"data": 0.0, "physics": 0.0, "total": 0.0}
    predictions: list[torch.Tensor] = []
    for start in range(0, len(x), 批大小):
        xb = x[start:start + 批大小].to(设备)
        yb = y[start:start + 批大小].to(设备)
        ob = obs[start:start + 批大小].to(设备)
        result = 模型(xb)
        data_loss = 计算数据损失(result["y"], yb, 损失尺度, 轴权重)
        physics_loss, _ = 计算物理损失(result, xb, ob, 损失尺度)
        total_loss = data_loss + physics_weight * physics_loss
        n = len(xb)
        totals["data"] += data_loss.item() * n
        totals["physics"] += physics_loss.item() * n
        totals["total"] += total_loss.item() * n
        if 保留预测:
            predictions.append(result["y"].cpu())
    metrics = {key: value / len(x) for key, value in totals.items()}
    return metrics, torch.cat(predictions) if predictions else None


def 训练(
    train_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    val_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    统计量: dict,
    运行目录: Path,
    设备: str,
    epochs: int,
    batch_size: int,
    physics_weight: float,
    early_stop_patience: int,
) -> Path:
    train_x, train_y, train_obs = train_data
    val_x, val_y, val_obs = val_data
    model = 创建模型(统计量, 设备)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=学习率
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=余弦首周期, T_mult=余弦周期倍率, eta_min=最小学习率
    )
    loss_scale = torch.tensor(统计量["loss_scale"], dtype=torch.float32, device=设备)
    axis_weight = torch.tensor(轴权重列表, dtype=torch.float32, device=设备)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    bem_trainable = sum(p.numel() for p in model.bem_force.parameters() if p.requires_grad)
    print(f"模型可训练参数：{trainable:,}")
    print(f"BEM 可训练参数：{bem_trainable}")

    config = {
        "architecture": "Frozen differentiable BEM Force + TCN shared KAN",
        "torque_definition": "full torque, no BEM torque",
        "epochs": epochs,
        "batch_size": batch_size,
        "physics_weight": physics_weight,
        "axis_weight": 轴权重列表,
        "trainable_parameters": trainable,
        "bem_trainable_parameters": bem_trainable,
        "optimizer": "Adam",
        "scheduler": "CosineAnnealingWarmRestarts",
    }
    (运行目录 / "training_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    best_val = float("inf")
    early_reference = float("inf")
    bad_epochs = 0
    best_path = 运行目录 / "best_model.pt"
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_x))
        sum_data = sum_physics = sum_total = 0.0
        batch_count = (len(train_x) + batch_size - 1) // batch_size
        bar = tqdm(range(0, len(train_x), batch_size), desc=f"Epoch {epoch}/{epochs}")
        for batch_index, start in enumerate(bar):
            index = order[start:start + batch_size]
            xb = train_x[index].to(设备)
            yb = train_y[index].to(设备)
            ob = train_obs[index].to(设备)

            optimizer.zero_grad(set_to_none=True)
            result = model(xb)
            data_loss = 计算数据损失(result["y"], yb, loss_scale, axis_weight)
            physics_loss, _ = 计算物理损失(result, xb, ob, loss_scale)
            total_loss = data_loss + physics_weight * physics_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            scheduler.step((epoch - 1) + (batch_index + 1) / batch_count)

            n = len(index)
            sum_data += data_loss.item() * n
            sum_physics += physics_loss.item() * n
            sum_total += total_loss.item() * n
            bar.set_postfix(
                data=f"{data_loss.item():.3f}",
                physics=f"{physics_loss.item():.3f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )

        val_metrics, _ = 评估(
            model, val_x, val_y, val_obs, 设备, batch_size,
            loss_scale, axis_weight, physics_weight,
        )
        record = {
            "epoch": epoch,
            "train_data_loss": sum_data / len(train_x),
            "train_physics_loss": sum_physics / len(train_x),
            "train_total_loss": sum_total / len(train_x),
            "val_data_loss": val_metrics["data"],
            "val_physics_loss": val_metrics["physics"],
            "val_total_loss": val_metrics["total"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        pd.DataFrame(history).to_csv(运行目录 / "history.csv", index=False)
        print(json.dumps(record, ensure_ascii=False))

        if val_metrics["total"] < best_val:
            best_val = val_metrics["total"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "statistics": 统计量,
                    "training_config": config,
                },
                best_path,
            )

        if val_metrics["total"] < early_reference - 早停最小改善:
            early_reference = val_metrics["total"]
            bad_epochs = 0
        else:
            bad_epochs += 1
        if early_stop_patience > 0 and bad_epochs >= early_stop_patience:
            print(f"Early stopping：{bad_epochs} 个 epoch 没有明显改善")
            break

    return best_path


def 计算RMSE(预测: np.ndarray, 真实: np.ndarray) -> dict:
    error = 预测 - 真实
    result = {
        "samples": len(预测),
        "force_rmse_N": float(np.sqrt(np.mean(error[:, :3] ** 2))),
        "torque_rmse_Nm": float(np.sqrt(np.mean(error[:, 3:] ** 2))),
    }
    for index, name in enumerate(["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]):
        result[f"{name}_rmse"] = float(np.sqrt(np.mean(error[:, index] ** 2)))
    return result


def 保存测试图(时间: np.ndarray, 预测: np.ndarray, 真实: np.ndarray, 目录: Path) -> None:
    目录.mkdir(parents=True, exist_ok=True)
    names = ["Force x [N]", "Force y [N]", "Force z [N]", "Torque x [Nm]", "Torque y [Nm]", "Torque z [Nm]"]
    for i, name in enumerate(names):
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(时间, 真实[:, i], label="Ground truth", linewidth=0.8)
        ax.plot(时间, 预测[:, i], label="BEM-Force + KAN", linewidth=0.8)
        ax.set_title(name)
        ax.set_xlabel("Time [s]")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(目录 / f"{name}.png", dpi=140)
        plt.close(fig)


def 主流程(args: argparse.Namespace) -> Path:
    np.random.seed(随机种子)
    torch.manual_seed(随机种子)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(随机种子)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = 1 if args.quick else args.epochs
    batch_size = min(args.batch_size, 64) if args.quick else args.batch_size
    max_samples = 4096 if args.quick else None
    run_dir = 输出根目录 / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)

    print("设备：", device)
    if device == "cuda":
        print("GPU：", torch.cuda.get_device_name(0))
    print("输出：", run_dir)

    train_files = 查找CSV(数据根目录 / "train")
    val_files = 查找CSV(数据根目录 / "validation")
    test_files = 查找CSV(数据根目录 / "test")
    if args.quick:
        train_files, val_files, test_files = train_files[:2], val_files[:1], test_files[:1]

    statistics = 计算训练集统计(train_files)
    (run_dir / "statistics.json").write_text(
        json.dumps(statistics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    train_x, train_y, train_obs, _ = 制作历史窗口(train_files, max_samples)
    val_x, val_y, val_obs, _ = 制作历史窗口(val_files, max_samples)
    print("训练/validation：", tuple(train_x.shape), tuple(val_x.shape))

    best_path = 训练(
        (train_x, train_y, train_obs),
        (val_x, val_y, val_obs),
        statistics,
        run_dir,
        device,
        epochs,
        batch_size,
        args.physics_weight,
        args.early_stop_patience,
    )

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model = 创建模型(checkpoint["statistics"], device)
    model.load_state_dict(checkpoint["model"])
    test_x, test_y, test_obs, _ = 制作历史窗口(test_files, max_samples)
    loss_scale = torch.tensor(statistics["loss_scale"], dtype=torch.float32, device=device)
    axis_weight = torch.tensor(轴权重列表, dtype=torch.float32, device=device)
    _, prediction = 评估(
        model, test_x, test_y, test_obs, device, batch_size,
        loss_scale, axis_weight, args.physics_weight, 保留预测=True,
    )
    metrics = 计算RMSE(prediction.numpy(), test_y.numpy())
    metrics["best_epoch"] = int(checkpoint["epoch"])
    (run_dir / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 只画一个连续 test segment，避免把多个 flight 强行连线。
    display_file = 数据根目录 / "test" / "bem_2021-02-23-10-48-03_seg_2.csv"
    if not display_file.exists():
        display_file = test_files[0]
    display_x, display_y, display_obs, display_time = 制作历史窗口(
        [display_file], None, 保留时间=True
    )
    _, display_prediction = 评估(
        model, display_x, display_y, display_obs, device, batch_size,
        loss_scale, axis_weight, args.physics_weight, 保留预测=True,
    )
    保存测试图(display_time, display_prediction.numpy(), display_y.numpy(), run_dir / "test_plots")

    history = pd.read_csv(run_dir / "history.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(history["epoch"], history["train_total_loss"], label="Train")
    ax.plot(history["epoch"], history["val_total_loss"], label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Total loss")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "loss_curve.png", dpi=150)
    plt.close(fig)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("完成：", run_dir)
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="可微 BEM-Force + TCN-KAN 训练")
    parser.add_argument("--quick", action="store_true", help="使用少量数据跑 1 epoch")
    parser.add_argument("--epochs", type=int, default=正式训练轮数)
    parser.add_argument("--batch_size", type=int, default=正式批大小)
    parser.add_argument(
        "--physics_weight", type=float, default=0.0,
        help="物理 loss 权重；当前示例与标签同源，默认为0",
    )
    parser.add_argument("--early_stop_patience", type=int, default=早停耐心)
    arguments = parser.parse_args()
    if arguments.epochs <= 0 or arguments.batch_size <= 0:
        parser.error("epochs 和 batch_size 必须大于0")
    if arguments.physics_weight < 0 or arguments.early_stop_patience < 0:
        parser.error("physics_weight 和 early_stop_patience 不能为负数")
    主流程(arguments)
