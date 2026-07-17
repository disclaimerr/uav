from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .common import select_device
from .data import feature_columns, find_csvs, load_normalization, make_windows
from .model import build_model
from .train import evaluate


def load_run(run_dir: str, checkpoint: str = "best_model.pt"):
    run = Path(run_dir); state = torch.load(run / checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]; device = select_device(cfg); features = feature_columns(cfg)
    model = build_model(cfg, cfg["data"]["history_len"] * len(features), device).to(device)
    model.load_state_dict(state["model"]); model.eval()
    return model, cfg, features, load_normalization(run / "normalization.json"), device


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run_dir", required=True); p.add_argument("--data_root"); p.add_argument("--checkpoint", default="best_model.pt"); a = p.parse_args()
    model, cfg, features, norm, device = load_run(a.run_dir, a.checkpoint)
    root = a.data_root or cfg["paths"]["test"]
    x, y, _ = make_windows(find_csvs(root, cfg["base_type"]), features, norm, cfg["data"]["history_len"], cfg["data"].get("sampling_rate", 1))
    result = evaluate(model, x, y, norm, device, cfg["training"].get("eval_batch_size", 8192))
    out = Path(a.run_dir) / "test_metrics.json"; out.write_text(json.dumps(result, indent=2), encoding="utf-8"); print(result)


if __name__ == "__main__": main()
