from __future__ import annotations
import math, inspect
from typing import Any, Callable
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

def call_supported(function: Callable[..., Any], **kwargs: Any) -> Any:
    parameters = inspect.signature(function).parameters
    selected = {key: value for key, value in kwargs.items() if key in parameters}
    return function(**selected)


class CiAtlasNet(nn.Module):
    """
    Trainable c_i branch in atlas coordinates.

    External signature remains ci_net(alpha, Mach), because the existing
    pressure residual functions use this interface. Internally, the network
    converts alpha to eta = alpha / sqrt(1-M^2).
    """

    def __init__(
        self,
        *,
        mach_min: float,
        mach_max: float,
        eta_min: float,
        eta_max: float,
        ci_init: float,
        width: int = 96,
        depth: int = 3,
    ) -> None:
        super().__init__()

        if mach_max <= mach_min:
            raise ValueError("mach_max must be greater than mach_min.")
        if eta_max <= eta_min:
            raise ValueError("eta_max must be greater than eta_min.")
        if depth < 1:
            raise ValueError("depth must be at least 1.")

        self.mach_min = float(mach_min)
        self.mach_max = float(mach_max)
        self.eta_min = float(eta_min)
        self.eta_max = float(eta_max)

        layers: list[nn.Module] = [nn.Linear(5, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.Tanh()])
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

        initial = max(float(ci_init), 1.0e-5)
        inverse_softplus = math.log(math.expm1(initial))

        with torch.no_grad():
            final_layer = self.net[-1]
            assert isinstance(final_layer, nn.Linear)
            final_layer.weight.mul_(0.05)
            final_layer.bias.fill_(inverse_softplus)

    def forward(self, alpha: torch.Tensor, mach: torch.Tensor) -> torch.Tensor:
        cutoff = torch.sqrt(torch.clamp(1.0 - mach**2, min=1.0e-12))
        eta = alpha / cutoff

        eta_normalized = (
            2.0 * (eta - self.eta_min) / (self.eta_max - self.eta_min) - 1.0
        )
        mach_normalized = (
            2.0 * (mach - self.mach_min) / (self.mach_max - self.mach_min) - 1.0
        )

        features = torch.cat(
            [
                eta_normalized,
                mach_normalized,
                eta_normalized**2,
                eta_normalized * mach_normalized,
                mach_normalized**2,
            ],
            dim=1,
        )
        return F.softplus(self.net(features)) + 1.0e-10


def ci_anchor_loss(
    ci_net: nn.Module,
    anchor_df: pd.DataFrame,
    device: torch.device,
) -> torch.Tensor:
    dtype = torch.float64

    alpha = torch.tensor(
        anchor_df["alpha"].to_numpy(dtype=float), device=device, dtype=dtype
    ).view(-1, 1)
    mach = torch.tensor(
        anchor_df["Mach"].to_numpy(dtype=float), device=device, dtype=dtype
    ).view(-1, 1)
    reference = torch.tensor(
        anchor_df["ci"].to_numpy(dtype=float), device=device, dtype=dtype
    ).view(-1, 1)

    prediction = ci_net(alpha, mach)
    scale = torch.clamp(reference.abs(), min=5.0e-2)
    return torch.mean(((prediction - reference) / scale) ** 2)


def gradient_norm(
    gradients: tuple[torch.Tensor | None, ...] | list[torch.Tensor | None],
) -> float:
    total = 0.0
    found = False
    for gradient in gradients:
        if gradient is None:
            continue
        found = True
        total += float(gradient.detach().double().pow(2).sum().cpu())
    return math.sqrt(total) if found else 0.0


def parameter_gradient_norm(module: nn.Module) -> float:
    return gradient_norm([parameter.grad for parameter in module.parameters()])


def anchor_metrics(
    ci_net: nn.Module,
    anchor_df: pd.DataFrame,
    device: torch.device,
) -> dict[str, float]:
    dtype = torch.float64
    alpha = torch.tensor(
        anchor_df["alpha"].to_numpy(dtype=float), device=device, dtype=dtype
    ).view(-1, 1)
    mach = torch.tensor(
        anchor_df["Mach"].to_numpy(dtype=float), device=device, dtype=dtype
    ).view(-1, 1)
    reference = torch.tensor(
        anchor_df["ci"].to_numpy(dtype=float), device=device, dtype=dtype
    ).view(-1, 1)

    with torch.no_grad():
        prediction = ci_net(alpha, mach)

    absolute = (prediction - reference).abs()
    scale = torch.clamp(reference.abs(), min=5.0e-2)

    return {
        "ci_anchor_mae_abs": float(absolute.mean().cpu()),
        "ci_anchor_linf_abs": float(absolute.max().cpu()),
        "ci_anchor_rel_rmse_scaled": float(
            torch.sqrt(torch.mean((absolute / scale) ** 2)).cpu()
        ),
    }

