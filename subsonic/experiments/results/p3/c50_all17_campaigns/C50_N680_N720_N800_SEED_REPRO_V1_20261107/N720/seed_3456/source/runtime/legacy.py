from __future__ import annotations
import math, inspect
from typing import Any, Callable
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from .base import FieldPQNet, real_mse, physics_losses

def torch_alpha_cut(mach: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.clamp(1.0 - mach**2, min=1e-14))


class CiGridIDW(nn.Module):
    """
    Fixed sparse 2D interpolant for c_i over coordinates (eta, Mach),
    where eta = alpha / sqrt(1-Mach^2).

    This is intentionally non-trainable: sparse scalar c_i data are used
    as fixed spectral information, while the PINN learns p/q continuously.
    """

    def __init__(
        self,
        anchor_df: pd.DataFrame,
        eta_scale: float = 0.25,
        mach_scale: float = 0.25,
        power: float = 4.0,
        eps: float = 1e-18,
    ):
        super().__init__()

        eta = torch.tensor(anchor_df["eta"].to_numpy(), dtype=torch.float64).view(1, -1)
        mach = torch.tensor(anchor_df["Mach"].to_numpy(), dtype=torch.float64).view(1, -1)
        ci = torch.tensor(anchor_df["ci"].to_numpy(), dtype=torch.float64).view(1, -1)

        self.register_buffer("anchor_eta", eta)
        self.register_buffer("anchor_mach", mach)
        self.register_buffer("anchor_ci", ci)

        self.eta_scale = float(eta_scale)
        self.mach_scale = float(mach_scale)
        self.power = float(power)
        self.eps = float(eps)

    def forward(self, alpha: torch.Tensor, mach: torch.Tensor) -> torch.Tensor:
        eta = alpha / torch_alpha_cut(mach)

        d2 = (
            ((eta - self.anchor_eta) / self.eta_scale) ** 2
            + ((mach - self.anchor_mach) / self.mach_scale) ** 2
        )

        weights = 1.0 / torch.clamp(d2, min=self.eps) ** (0.5 * self.power)
        ci_interp = torch.sum(weights * self.anchor_ci, dim=1, keepdim=True) / torch.sum(weights, dim=1, keepdim=True)

        min_d2, idx = torch.min(d2, dim=1, keepdim=True)
        ci_exact = torch.gather(self.anchor_ci.expand(alpha.shape[0], -1), 1, idx)
        ci = torch.where(min_d2 < 1e-20, ci_exact, ci_interp)

        return ci


def sample_batch_eta(
    n: int,
    ymax: float,
    central_ymax: float,
    mach_min: float,
    mach_max: float,
    eta_min: float,
    eta_max: float,
    device,
):
    dtype = torch.float64

    n1 = n // 2
    n2 = n - n1

    y_uniform = -ymax + 2.0 * ymax * torch.rand(n1, 1, device=device, dtype=dtype)
    y_central = -central_ymax + 2.0 * central_ymax * torch.rand(n2, 1, device=device, dtype=dtype)
    y = torch.cat([y_uniform, y_central], dim=0)
    y.requires_grad_(True)

    mach = mach_min + (mach_max - mach_min) * torch.rand(n, 1, device=device, dtype=dtype)
    eta = eta_min + (eta_max - eta_min) * torch.rand(n, 1, device=device, dtype=dtype)

    alpha = eta * torch_alpha_cut(mach)

    return y, alpha, mach, eta


def parity_loss_eta(
    field: FieldPQNet,
    n: int,
    sym_ymax: float,
    mach_min: float,
    mach_max: float,
    eta_min: float,
    eta_max: float,
    device,
):
    dtype = torch.float64

    y = sym_ymax * torch.rand(n, 1, device=device, dtype=dtype)
    mach = mach_min + (mach_max - mach_min) * torch.rand(n, 1, device=device, dtype=dtype)
    eta = eta_min + (eta_max - eta_min) * torch.rand(n, 1, device=device, dtype=dtype)
    alpha = eta * torch_alpha_cut(mach)

    p_plus, q_plus = field(y, alpha, mach)
    p_minus, q_minus = field(-y, alpha, mach)

    return (
        real_mse(p_minus.real - p_plus.real)
        + real_mse(p_minus.imag + p_plus.imag)
        + real_mse(q_minus.real + q_plus.real)
        + real_mse(q_minus.imag - q_plus.imag)
    )

