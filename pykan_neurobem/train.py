from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .common import load_config, new_run_dir, save_checkpoint, seed_all, select_device
from .data import compute_normalization, feature_columns, find_csvs, make_windows, save_normalization, unnormalize
from .model import build_model
from .visualize import save_effect_plots


def metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    err = pred - target
    result = {"rmse_force": float(np.sqrt(np.mean(err[:, :3] ** 2))),
              "rmse_torque": float(np.sqrt(np.mean(err[:, 3:] ** 2))),
              "mae_force": float(np.mean(np.abs(err[:, :3]))),
              "mae_torque": float(np.mean(np.abs(err[:, 3:])))}
    for i, name in enumerate(("fx", "fy", "fz", "tx", "ty", "tz")):
        result[f"rmse_{name}"] = float(np.sqrt(np.mean(err[:, i] ** 2)))
    return result


def loss_value(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    # Match the original ForceLoss + TorqueLoss: mean over samples, sum over axes.
    return ((pred - target).square() * weights).sum(dim=-1).mean()


def cosine_restart_factor(step: int, first_steps: int, t_mul: float,
                          m_mul: float, alpha: float) -> float:
    """TensorFlow CosineDecayRestarts-compatible multiplier."""
    completed = step / first_steps
    if t_mul == 1.0:
        restart = math.floor(completed)
        fraction = completed - restart
    else:
        restart = math.floor(math.log(1.0 - completed * (1.0 - t_mul), t_mul))
        consumed = (1.0 - t_mul ** restart) / (1.0 - t_mul)
        fraction = (completed - consumed) / (t_mul ** restart)
    amplitude = m_mul ** restart
    cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
    return amplitude * ((1.0 - alpha) * cosine + alpha)


@torch.no_grad()
def predict_batches(model, x: torch.Tensor, device: str, batch_size: int) -> torch.Tensor:
    model.eval()
    return torch.cat([model.flat(x[i:i + batch_size].to(device)).cpu()
                      for i in range(0, len(x), batch_size)])


@torch.no_grad()
def validate(model, x, y, norm, device, batch_size, weights):
    pred_norm = predict_batches(model, x, device, batch_size)
    normalized_loss = float(loss_value(pred_norm, y, weights.cpu()))
    pred = unnormalize(pred_norm.numpy(), norm); true = unnormalize(y.numpy(), norm)
    return normalized_loss, metrics(pred, true), pred, true


def train_epoch(model, optimizer, scheduler, x, y, batch_size, weights, device, epoch, epochs):
    model.train(); order = torch.randperm(len(x)); total = 0.0
    bar = tqdm(range(0, len(x), batch_size), desc=f"Epoch {epoch}/{epochs}")
    for start in bar:
        ids = order[start:start + batch_size]
        xb, yb = x[ids].to(device), y[ids].to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_value(model.flat(xb), yb, weights)
        loss.backward(); optimizer.step(); scheduler.step()
        loss_scalar = loss.detach().item()
        total += loss_scalar * len(ids)
        bar.set_postfix(loss=f"{loss_scalar:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")
    return total / len(x)


def run(config_path: str) -> str:
    cfg = load_config(config_path); seed_all(int(cfg.get("seed", 1)))
    device = select_device(cfg); run_dir = new_run_dir(cfg); plots_dir = run_dir / "test_plots"
    shutil.copy2(config_path, run_dir / "settings.yaml")
    features = feature_columns(cfg); dc, tc = cfg["data"], cfg["training"]
    train_paths = find_csvs(cfg["paths"]["train"], cfg["base_type"])
    val_paths = find_csvs(cfg["paths"]["val"], cfg["base_type"])
    test_paths = find_csvs(cfg["paths"]["test"], cfg["base_type"])
    print(f"Flight-disjoint segments: train={len(train_paths)}, val={len(val_paths)}, test={len(test_paths)}")
    norm = compute_normalization(train_paths, features); save_normalization(norm, run_dir / "normalization.json")
    args = (features, norm, dc["history_len"], dc.get("sampling_rate", 1))
    xtr, ytr, _ = make_windows(train_paths, *args, tc.get("max_train_samples"), cfg.get("seed", 1))
    xva, yva, _ = make_windows(val_paths, *args, tc.get("max_val_samples"), cfg.get("seed", 1))
    print(f"Windows: train={len(xtr)}, validation={len(xva)}; input_dim={xtr.shape[1]}; device={device}")

    model = build_model(cfg, xtr.shape[1], device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(tc.get("lr", 1e-3)),
                                 weight_decay=float(tc.get("weight_decay", 0.0)))
    epochs, batch_size = int(tc["epochs"]), int(tc["batch_size"])
    steps_per_epoch = math.ceil(len(xtr) / batch_size)
    first_steps = int(tc.get("scheduler_first_decay_steps", 10000))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: cosine_restart_factor(
            step, first_steps, float(tc.get("scheduler_t_mul", 1.5)),
            float(tc.get("scheduler_m_mul", 0.75)), float(tc.get("scheduler_alpha", 0.01))))
    start_epoch = 1
    resume = tc.get("resume")
    if resume:
        state = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        if "optimizer" in state: optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state: scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
    weights = torch.tensor([*cfg["loss"]["axis_weight_force"], *cfg["loss"]["axis_weight_torque"]],
                           dtype=torch.float32, device=device)
    print(f"Training {epochs} true epochs, {steps_per_epoch} steps/epoch, batch={batch_size}")
    history, best_loss = [], float("inf")
    save_every = int(tc.get("save_every_n_epochs", 5))
    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_epoch(model, optimizer, scheduler, xtr, ytr, batch_size, weights, device, epoch, epochs)
        val_loss, val_metrics, _, _ = validate(model, xva, yva, norm, device, int(tc.get("eval_batch_size", batch_size)), weights)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
               "lr": optimizer.param_groups[0]["lr"], **val_metrics}
        history.append(row); pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"Epoch {epoch}: train={train_loss:.5f}, val={val_loss:.5f}, "
              f"force_rmse={val_metrics['rmse_force']:.5f}, torque_rmse={val_metrics['rmse_torque']:.5f}")
        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(run_dir / "best_model.pt", model, cfg, epoch, row, optimizer, scheduler)
        if epoch % save_every == 0 or epoch == epochs:
            save_checkpoint(run_dir / f"checkpoint_epoch_{epoch:03d}.pt", model, cfg, epoch, row, optimizer, scheduler)

    # Reload the best validation model, then evaluate the untouched test split.
    best = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    xte, yte, info = make_windows(test_paths, *args, tc.get("max_test_samples"), cfg.get("seed", 1), include_info=True)
    test_loss, test_metrics, pred, truth = validate(model, xte, yte, norm, device,
                                                    int(tc.get("eval_batch_size", batch_size)), weights)
    test_metrics.update({"normalized_loss": test_loss, "best_epoch": int(best["epoch"]),
                         "test_samples": len(xte), "device": device})
    (run_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    save_effect_plots(pred, truth, info, plots_dir, int(tc.get("max_plot_points", 50000)))
    print(f"Training, test evaluation, and plots saved to {run_dir}\nTest metrics: {test_metrics}")
    return str(run_dir)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--settings_file", required=True); a = p.parse_args(); run(a.settings_file)


if __name__ == "__main__": main()
