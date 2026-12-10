"""Direct complex pressure and physical gradient; subsonic-to-supersonic ablation.

Two variants are identical except for the learned derivative variable:
 'p_grad': neural raw d is the physical dp/dy
 'p_scaled': neural raw d is Q=(dp/dy)/alpha; forward returns physical dp/dy.
The pressure gauge is imposed as p(xi=0)=1+0i at every (M,alpha).
"""
from __future__ import annotations

import torch
from src.models.kh_supersonic_global_kappa_q_logamp import (
    KHSupersonicGlobalPINN, ModalNet2D, build_mlp
)


class ModalDirectNet2D(ModalNet2D):
    def __init__(self, *, alpha_min, alpha_max, mach_min, mach_max, xi_max,
                 width, depth, n_frequencies):
        super().__init__(alpha_min=alpha_min, alpha_max=alpha_max,
                         mach_min=mach_min, mach_max=mach_max, xi_max=xi_max,
                         width=width, depth=depth, n_frequencies=n_frequencies)
        # Original encoder and hidden-depth definition, with four physical outputs.
        self.net = build_mlp(4 + self.encoding.output_dim, 4,
                             width=width, depth=depth)


class KHSupersonicDirectPINN(KHSupersonicGlobalPINN):
    def __init__(self, *, variant: str, **kwargs):
        if variant not in ('p_grad','p_scaled'):
            raise ValueError(f'Unsupported modal variant: {variant}')
        super().__init__(**kwargs)
        self.modal_variant = variant
        modal_kwargs = dict(
            alpha_min=kwargs['alpha_min'], alpha_max=kwargs['alpha_max'],
            mach_min=kwargs['mach_min'], mach_max=kwargs['mach_max'],
            xi_max=kwargs['xi_max'], width=kwargs['modal_width'],
            depth=kwargs['modal_depth'], n_frequencies=kwargs['n_frequencies'])
        self.modal_low = ModalDirectNet2D(**modal_kwargs)
        if self.mode_experts == 2:
            self.modal_high = ModalDirectNet2D(**modal_kwargs)
        # spectral_net and gate_net remain the original exact implementations.

    def forward(self, xi, alpha, mach=None):
        mach = self._resolve_mach(alpha, mach)
        raw = self.modal_raw(xi, alpha, mach)
        # One global complex gauge for all predicted fields. Note the center
        # value is independent of xi, preserving d(raw p)/dy.
        center = self.modal_raw(torch.zeros_like(xi), alpha, mach)
        pressure = raw[:, :2] - center[:, :2]
        pressure = torch.cat((pressure[:, :1] + 1.0, pressure[:, 1:2]), dim=-1)
        derivative = raw[:, 2:4]
        if self.modal_variant == 'p_scaled':
            derivative = alpha * derivative
        return torch.cat((pressure, derivative), dim=-1)
