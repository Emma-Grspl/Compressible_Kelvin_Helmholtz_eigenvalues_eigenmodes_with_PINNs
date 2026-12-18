from __future__ import annotations
import math, inspect
from typing import Any, Callable
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from .legacy import torch_alpha_cut, CiGridIDW, sample_batch_eta, parity_loss_eta, physics_losses

class FieldPQNet(nn.Module):
    """
    Eta-aware p/q network.

    Same external call signature as the previous FieldPQNet:
        field(y, alpha, mach) -> p, q

    But internally it uses the natural subsonic coordinate:
        eta = alpha / sqrt(1 - Mach^2)
    """

    def __init__(
        self,
        ymax: float,
        alpha_min: float,
        alpha_max: float,
        mach_min: float,
        mach_max: float,
        eta_min: float = 0.20,
        eta_max: float = 0.85,
        width: int = 256,
        depth: int = 7,
        n_freq: int = 12,
    ):
        super().__init__()

        self.ymax = float(ymax)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.mach_min = float(mach_min)
        self.mach_max = float(mach_max)
        self.eta_min = float(eta_min)
        self.eta_max = float(eta_max)
        self.n_freq = int(n_freq)

        # z, alpha_norm, mach_norm, eta_norm, alpha_cut_norm,
        # tanh(alpha*y), tanh(alpha_cut*y)
        in_dim = 7 + 2 * n_freq

        layers = [nn.Linear(in_dim, width), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.SiLU()]
        layers += [nn.Linear(width, 4)]

        self.net = nn.Sequential(*layers)

        with torch.no_grad():
            self.net[-1].weight.mul_(0.05)
            self.net[-1].bias.zero_()
            self.net[-1].bias[0] = 1.0

    def normalize_alpha(self, alpha: torch.Tensor) -> torch.Tensor:
        den = max(self.alpha_max - self.alpha_min, 1e-12)
        return 2.0 * (alpha - self.alpha_min) / den - 1.0

    def normalize_mach(self, mach: torch.Tensor) -> torch.Tensor:
        den = max(self.mach_max - self.mach_min, 1e-12)
        return 2.0 * (mach - self.mach_min) / den - 1.0

    def normalize_eta(self, eta: torch.Tensor) -> torch.Tensor:
        den = max(self.eta_max - self.eta_min, 1e-12)
        return 2.0 * (eta - self.eta_min) / den - 1.0

    def features(self, y: torch.Tensor, alpha: torch.Tensor, mach: torch.Tensor) -> torch.Tensor:
        z = y / self.ymax

        alpha_cut = torch_alpha_cut(mach)
        eta = alpha / alpha_cut

        a = self.normalize_alpha(alpha)
        m = self.normalize_mach(mach)
        e = self.normalize_eta(eta)

        # alpha_cut ranges approximately in [0,1]. Put it on roughly [-1,1].
        k = 2.0 * alpha_cut - 1.0

        # Additional shape coordinates. These help distinguish broad/compact modes.
        ay = torch.tanh(alpha * y)
        ky = torch.tanh(alpha_cut * y)

        feats = [z, a, m, e, k, ay, ky]

        for j in range(1, self.n_freq + 1):
            feats.append(torch.sin(math.pi * j * z))
            feats.append(torch.cos(math.pi * j * z))

        return torch.cat(feats, dim=1)

    def forward(self, y: torch.Tensor, alpha: torch.Tensor, mach: torch.Tensor):
        out = self.net(self.features(y, alpha, mach))
        pr, pi, qr, qi = out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4]
        p = torch.complex(pr, pi)
        q = torch.complex(qr, qi)
        return p, q

