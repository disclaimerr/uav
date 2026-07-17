from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch

COLUMNS = [
    "t", "ang acc x", "ang acc y", "ang acc z", "ang vel x", "ang vel y", "ang vel z",
    "quat x", "quat y", "quat z", "quat w", "acc x", "acc y", "acc z", "vel x", "vel y",
    "vel z", "pos x", "pos y", "pos z", "mot 1", "mot 2", "mot 3", "mot 4", "dmot 1",
    "dmot 2", "dmot 3", "dmot 4", "vbat", "model_fx", "model_fy", "model_fz", "model_tx",
    "model_ty", "model_tz", "residual_fx", "residual_fy", "residual_fz", "residual_tx",
    "residual_ty", "residual_tz",
]
LABEL_COLUMNS = ["residual_fx", "residual_fy", "residual_fz", "residual_tx", "residual_ty", "residual_tz"]
INFO_COLUMNS = ["t", "model_fx", "model_fy", "model_fz", "model_tx", "model_ty", "model_tz"]


def feature_columns(cfg: dict) -> list[str]:
    flags = cfg["data"]
    groups = [
        ("use_pos", ["pos x", "pos y", "pos z"]),
        ("use_att", ["quat w", "quat x", "quat y", "quat z"]),
        ("use_angvel", ["ang vel x", "ang vel y", "ang vel z"]),
        ("use_linvel", ["vel x", "vel y", "vel z"]),
        ("use_motors", ["mot 1", "mot 2", "mot 3", "mot 4"]),
        ("use_base_force", ["model_fx", "model_fy", "model_fz"]),
        ("use_base_torque", ["model_tx", "model_ty", "model_tz"]),
    ]
    result = [name for flag, names in groups if flags.get(flag, False) for name in names]
    if not result:
        raise ValueError("At least one input feature group must be enabled")
    return result


def find_csvs(root: str | Path, base_type: str) -> list[Path]:
    root = Path(root)
    files = [root] if root.is_file() else sorted(root.rglob(f"{base_type}_*.csv"))
    if not files:
        raise FileNotFoundError(f"No {base_type}_*.csv files found under {root}")
    return files


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, names=COLUMNS, header=None)
    if frame.shape[1] != len(COLUMNS):
        raise ValueError(f"{path} has {frame.shape[1]} columns; expected {len(COLUMNS)}")
    return frame


def compute_normalization(paths: Iterable[Path], features: list[str]) -> dict[str, list[float]]:
    # Streaming sums avoid duplicating the full training set in RAM.
    count = 0
    sx = sx2 = sy = sy2 = None
    for path in paths:
        df = _read(path)
        x, y = df[features].to_numpy(np.float64), df[LABEL_COLUMNS].to_numpy(np.float64)
        count += len(df)
        sx = x.sum(0) if sx is None else sx + x.sum(0)
        sx2 = (x*x).sum(0) if sx2 is None else sx2 + (x*x).sum(0)
        sy = y.sum(0) if sy is None else sy + y.sum(0)
        sy2 = (y*y).sum(0) if sy2 is None else sy2 + (y*y).sum(0)
    xm, ym = sx / count, sy / count
    xs = np.sqrt(np.maximum(sx2 / count - xm*xm, 1e-12))
    ys = np.sqrt(np.maximum(sy2 / count - ym*ym, 1e-12))
    return {"input_mean": xm.tolist(), "input_std": xs.tolist(), "output_mean": ym.tolist(), "output_std": ys.tolist()}


def save_normalization(norm: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(norm, indent=2), encoding="utf-8")


def load_normalization(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_windows(paths: Iterable[Path], features: list[str], norm: dict, history: int,
                 sampling_rate: int = 1, max_samples: int | None = None, seed: int = 1,
                 include_info: bool = False) -> tuple[torch.Tensor, torch.Tensor, np.ndarray | None]:
    xs, ys, infos = [], [], []
    # Keep window tensors float32. Float64 broadcasting would temporarily double
    # RAM for the 1.2M-window full split.
    xm, xsd = np.asarray(norm["input_mean"], dtype=np.float32), np.asarray(norm["input_std"], dtype=np.float32)
    ym, ysd = np.asarray(norm["output_mean"], dtype=np.float32), np.asarray(norm["output_std"], dtype=np.float32)
    for path in paths:
        df = _read(path)
        x = (df[features].to_numpy(np.float32) - xm) / xsd
        y = (df[LABEL_COLUMNS].to_numpy(np.float32) - ym) / ysd
        end = np.arange((history - 1) * sampling_rate, len(df))
        idx = end[:, None] - np.arange(history - 1, -1, -1)[None, :] * sampling_rate
        xs.append(x[idx].reshape(len(end), -1))
        ys.append(y[end])
        if include_info:
            infos.append(df[INFO_COLUMNS].to_numpy(np.float32)[end])
    x_all, y_all = np.concatenate(xs), np.concatenate(ys)
    info_all = np.concatenate(infos) if include_info else None
    if max_samples and len(x_all) > max_samples:
        chosen = np.random.default_rng(seed).choice(len(x_all), max_samples, replace=False)
        x_all, y_all = x_all[chosen], y_all[chosen]
        if info_all is not None:
            info_all = info_all[chosen]
    return torch.from_numpy(x_all.astype(np.float32)), torch.from_numpy(y_all.astype(np.float32)), info_all


def unnormalize(y: np.ndarray, norm: dict) -> np.ndarray:
    return y * np.asarray(norm["output_std"]) + np.asarray(norm["output_mean"])
