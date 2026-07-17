from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("train", "val", "test", "output_root"):
        if key not in cfg["paths"]:
            raise ValueError(f"Missing paths.{key}")
    return cfg


def select_device(cfg: dict) -> str:
    requested = cfg.get("device", "cuda")
    return "cuda" if requested.startswith("cuda") and torch.cuda.is_available() else "cpu"


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def new_run_dir(cfg: dict) -> Path:
    root = Path(cfg["paths"]["output_root"])
    run = root / datetime.now().strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True, exist_ok=False)
    return run


def save_checkpoint(path: Path, model, cfg: dict, epoch: int, metrics: dict,
                    optimizer=None, scheduler=None) -> None:
    state = {"model": model.state_dict(), "config": cfg, "epoch": epoch, "metrics": metrics}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    torch.save(state, path)
    path.with_suffix(".json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def weighted_loss(weights: list[float]):
    w = torch.tensor(weights, dtype=torch.float32)
    def loss(pred, target):
        return ((pred - target).square() * w.to(pred.device)).mean()
    return loss
