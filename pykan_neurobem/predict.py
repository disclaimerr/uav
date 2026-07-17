from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import LABEL_COLUMNS, find_csvs, make_windows, unnormalize
from .evaluate import load_run


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run_dir", required=True); p.add_argument("--data_root", required=True); p.add_argument("--output_dir", required=True); p.add_argument("--checkpoint", default="best_model.pt"); a = p.parse_args()
    model, cfg, features, norm, device = load_run(a.run_dir, a.checkpoint); out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    for path in find_csvs(a.data_root, cfg["base_type"]):
        x, y, info = make_windows([path], features, norm, cfg["data"]["history_len"], cfg["data"].get("sampling_rate", 1), include_info=True)
        with torch.no_grad(): pred = unnormalize(model.flat(x.to(device)).cpu().numpy(), norm)
        true = unnormalize(y.numpy(), norm)
        data = {"t": info[:, 0]}
        for i, name in enumerate(LABEL_COLUMNS): data[f"pred_{name}"] = pred[:, i]; data[f"true_{name}"] = true[:, i]
        # Total = BEM base prediction + learned residual.
        for i, name in enumerate(("fx", "fy", "fz", "tx", "ty", "tz")): data[f"total_{name}"] = info[:, i+1] + pred[:, i]
        pd.DataFrame(data).to_csv(out / f"{path.stem}_pykan.csv", index=False)
        print(out / f"{path.stem}_pykan.csv")


if __name__ == "__main__": main()
