from __future__ import annotations
import math, inspect
from typing import Any, Callable
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

def complex_mse(z: torch.Tensor) -> torch.Tensor:
    return torch.mean(z.real**2 + z.imag**2)


def real_mse(x: torch.Tensor) -> torch.Tensor:
    return torch.mean(x**2)


def grad_complex(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    gr = torch.autograd.grad(z.real.sum(), y, create_graph=True, retain_graph=True)[0]
    gi = torch.autograd.grad(z.imag.sum(), y, create_graph=True, retain_graph=True)[0]
    return torch.complex(gr, gi)


def torch_sqrt_pos(z: torch.Tensor) -> torch.Tensor:
    q = torch.sqrt(z)
    q = torch.where(q.real < 0.0, -q, q)
    q = torch.where((q.real.abs() < 1e-14) & (q.imag < 0.0), -q, q)
    return q


class FieldPQNet(nn.Module):
    def __init__(
        self,
        ymax: float,
        alpha_min: float,
        alpha_max: float,
        mach_min: float,
        mach_max: float,
        width: int = 192,
        depth: int = 6,
        n_freq: int = 8,
    ):
        super().__init__()
        self.ymax = float(ymax)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.mach_min = float(mach_min)
        self.mach_max = float(mach_max)
        self.n_freq = int(n_freq)

        in_dim = 3 + 2 * n_freq
        layers = [nn.Linear(in_dim, width), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.SiLU()]
        layers += [nn.Linear(width, 4)]
        self.net = nn.Sequential(*layers)

        with torch.no_grad():
            self.net[-1].weight.mul_(0.05)
            self.net[-1].bias.zero_()
            self.net[-1].bias[0] = 1.0  # Re p starts near 1.

    def normalize_alpha(self, alpha: torch.Tensor) -> torch.Tensor:
        den = max(self.alpha_max - self.alpha_min, 1e-12)
        return 2.0 * (alpha - self.alpha_min) / den - 1.0

    def normalize_mach(self, mach: torch.Tensor) -> torch.Tensor:
        den = max(self.mach_max - self.mach_min, 1e-12)
        if den < 1e-11:
            return torch.zeros_like(mach)
        return 2.0 * (mach - self.mach_min) / den - 1.0

    def features(self, y: torch.Tensor, alpha: torch.Tensor, mach: torch.Tensor) -> torch.Tensor:
        z = y / self.ymax
        a = self.normalize_alpha(alpha)
        m = self.normalize_mach(mach)

        feats = [z, a, m]
        for k in range(1, self.n_freq + 1):
            feats.append(torch.sin(math.pi * k * z))
            feats.append(torch.cos(math.pi * k * z))
        return torch.cat(feats, dim=1)

    def forward(self, y: torch.Tensor, alpha: torch.Tensor, mach: torch.Tensor):
        out = self.net(self.features(y, alpha, mach))
        pr, pi, qr, qi = out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4]
        p = torch.complex(pr, pi)
        q = torch.complex(qr, qi)
        return p, q


def physics_losses(
    field: FieldPQNet,
    ci_net: CiNet,
    y: torch.Tensor,
    alpha: torch.Tensor,
    mach: torch.Tensor,
    ymax: float,
    detach_ci: bool,
):
    p, q = field(y, alpha, mach)

    ci = ci_net(alpha, mach)
    ci_phys = ci.detach() if detach_ci else ci
    c = torch.complex(torch.zeros_like(ci_phys), ci_phys)

    dp = grad_complex(p, y)
    dq = grad_complex(q, y)

    U = torch.tanh(y)
    Up = 1.0 - U * U
    Uc = torch.complex(U, torch.zeros_like(U))
    Upc = torch.complex(Up, torch.zeros_like(Up))

    denom = Uc - c
    A = 2.0 * Upc / denom
    B = alpha**2 * (1.0 - mach**2 * denom**2)

    r_compat = dp - q
    r_ode = dq - A * q - B * p

    loss_compat = complex_mse(r_compat)
    loss_ode = complex_mse(r_ode)

    y0 = torch.zeros_like(y)
    y0.requires_grad_(True)
    p0, q0 = field(y0, alpha, mach)
    loss_gauge = torch.mean((p0.real - 1.0) ** 2 + p0.imag**2)
    loss_q_center = torch.mean(q0.real**2)

    yL = torch.full_like(y, -ymax)
    yR = torch.full_like(y, ymax)

    pL, qL = field(yL, alpha, mach)
    pR, qR = field(yR, alpha, mach)

    minus_one = torch.complex(-torch.ones_like(alpha), torch.zeros_like(alpha))
    plus_one = torch.complex(torch.ones_like(alpha), torch.zeros_like(alpha))

    lam_left = alpha * torch_sqrt_pos(1.0 - mach**2 * (minus_one - c) ** 2)
    lam_right = alpha * torch_sqrt_pos(1.0 - mach**2 * (plus_one - c) ** 2)

    r_bc_left = qL - lam_left * pL
    r_bc_right = qR + lam_right * pR
    loss_bc = complex_mse(r_bc_left) + complex_mse(r_bc_right)

    return {
        "compat": loss_compat,
        "ode": loss_ode,
        "bc": loss_bc,
        "gauge": loss_gauge,
        "q_center": loss_q_center,
        "ci_mean": ci.mean(),
    }

