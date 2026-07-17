from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESIDUAL_NAMES = ["Res. Force x [N]", "Res. Force y [N]", "Res. Force z [N]",
                  "Res. Torque x [Nm]", "Res. Torque y [Nm]", "Res. Torque z [Nm]"]
TOTAL_NAMES = ["Tot. Force x [N]", "Tot. Force y [N]", "Tot. Force z [N]",
               "Tot. Torque x [Nm]", "Tot. Torque y [Nm]", "Tot. Torque z [Nm]"]


def _plot_indices(n: int, max_points: int) -> np.ndarray:
    return np.arange(n) if n <= max_points else np.linspace(0, n - 1, max_points, dtype=np.int64)


def save_effect_plots(pred: np.ndarray, labels: np.ndarray, infos: np.ndarray,
                      output_dir: str | Path, max_points: int = 50000) -> None:
    """Reproduce NeuroBEM's 6 residual and 6 cumulative test plots and CSVs."""
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    idx = _plot_indices(len(pred), max_points)
    t, base = infos[:, 0], infos[:, 1:7]
    for i, name in enumerate(RESIDUAL_NAMES):
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(t[idx], pred[idx, i], label="Prediction", linewidth=0.8)
        ax.plot(t[idx], labels[idx, i], label="Label", linewidth=0.8)
        ax.set(title=name, xlabel="Time [s]", ylabel="Residual Force [N]" if i < 3 else "Residual Torque [Nm]")
        ax.legend(loc="upper right"); ax.grid(True); fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=140); plt.close(fig)
        pd.DataFrame({"time": t, "ground_truth_residual": labels[:, i],
                      "network_prediction": pred[:, i]}).to_csv(output / f"{name}.csv", index=False)
    for i, name in enumerate(TOTAL_NAMES):
        truth_total, pred_total = labels[:, i] + base[:, i], pred[:, i] + base[:, i]
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(t[idx], pred_total[idx], label="Prediction", linewidth=0.8)
        ax.plot(t[idx], truth_total[idx], label="Ground Truth", linewidth=0.8)
        ax.plot(t[idx], base[idx, i], label="Base Model", linewidth=0.8)
        ax.set(title=name, xlabel="Time [s]", ylabel="Total Force [N]" if i < 3 else "Total Torque [Nm]")
        ax.legend(loc="upper right"); ax.grid(True); fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=140); plt.close(fig)
        pd.DataFrame({"time": t, "ground_truth": truth_total,
                      "network_prediction": pred_total,
                      "base_model_prediction": base[:, i]}).to_csv(output / f"{name}.csv", index=False)

    # A compact overview is useful outside TensorBoard.
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharex=False)
    for i, ax in enumerate(axes.flat):
        ax.plot(t[idx], pred[idx, i] + base[idx, i], label="KAN+BEM", linewidth=0.7)
        ax.plot(t[idx], labels[idx, i] + base[idx, i], label="Ground truth", linewidth=0.7)
        ax.plot(t[idx], base[idx, i], label="BEM", linewidth=0.7)
        ax.set_title(TOTAL_NAMES[i]); ax.grid(True)
    axes[0, 0].legend(); fig.tight_layout(); fig.savefig(output / "test_overview.png", dpi=140); plt.close(fig)
