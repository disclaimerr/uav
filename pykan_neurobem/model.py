from __future__ import annotations

import torch
from kan import KAN


class NeuroBEMKAN(torch.nn.Module):
    """Shape-compatible KAN: (..., history, features) -> (..., 1, 6)."""
    def __init__(self, width: list[int], grid: int = 3, spline_order: int = 3,
                 seed: int = 1, device: str = "cpu", ckpt_path: str = "./model",
                 two_heads: bool = False):
        super().__init__()
        self.width = width
        self.two_heads = two_heads
        common = dict(grid=grid, k=spline_order, device=device, symbolic_enabled=False,
                      auto_save=False, save_act=False, ckpt_path=ckpt_path)
        if two_heads:
            head_width = [*width[:-1], 3]
            self.force_kan = KAN(width=head_width, seed=seed, **common)
            self.torque_kan = KAN(width=head_width, seed=seed + 1, **common)
        else:
            self.kan = KAN(width=width, seed=seed, **common)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.flat(x).reshape(x.shape[0], 1, 6)

    def flat(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(x.shape[0], -1)
        if self.two_heads:
            return torch.cat((self.force_kan(x), self.torque_kan(x)), dim=-1)
        return self.kan(x)


def build_model(cfg: dict, input_dim: int, device: str) -> NeuroBEMKAN:
    mc = cfg["model"]
    width = [input_dim, *[int(v) for v in mc.get("hidden", [])], 6]
    return NeuroBEMKAN(width, int(mc.get("grid", 3)), int(mc.get("spline_order", 3)),
                       int(cfg.get("seed", 1)), device, cfg["paths"]["output_root"],
                       bool(mc.get("two_heads", False)))
