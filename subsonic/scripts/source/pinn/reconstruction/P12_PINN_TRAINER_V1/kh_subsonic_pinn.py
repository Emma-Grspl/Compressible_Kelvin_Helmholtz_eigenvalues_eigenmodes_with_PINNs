"""RECONSTRUCTED_V1 fixed-Mach subsonic PINN used by P1/P2.

This is not the missing historical source and must never be labelled
HISTORICAL_EXACT.  Its architecture is reconstructed from the frozen P1/P2
launchers/configurations, the certified residual, frozen checkpoint consumers,
and the divergent local implementation documented in HISTORICAL_COMPARISON.md.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

RECONSTRUCTION_ID = "RECONSTRUCTED_V1"
EXPECTED_HISTORICAL_SHA256 = "53cd8296e5de062adabbc4bbb04d8c57fb64f120b9ae14e61af99640b5dd2e50"


class FourierEncoding(nn.Module):
    def __init__(self, in_features: int, num_frequencies: int, scale: float = 1.0):
        super().__init__()
        if num_frequencies <= 0:
            self.register_buffer("B", torch.empty(in_features, 0))
        else:
            self.register_buffer("B", torch.randn(in_features, num_frequencies) * float(scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.B.numel() == 0:
            return x
        projection = 2.0 * math.pi * x @ self.B
        return torch.cat([torch.sin(projection), torch.cos(projection)], dim=-1)


def build_mlp(in_dim: int, out_dim: int, *, hidden_dim: int, depth: int, activation: str) -> nn.Sequential:
    if depth < 1:
        raise ValueError("depth must be >= 1")
    act_factory: type[nn.Module]
    if activation == "tanh":
        act_factory = nn.Tanh
    elif activation == "silu":
        act_factory = nn.SiLU
    else:
        raise ValueError(f"unsupported activation={activation!r}")
    layers: list[nn.Module] = []
    current = int(in_dim)
    for _ in range(int(depth)):
        layers.extend([nn.Linear(current, int(hidden_dim)), act_factory()])
        current = int(hidden_dim)
    layers.append(nn.Linear(current, int(out_dim)))
    net = nn.Sequential(*layers)
    for module in net.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            nn.init.zeros_(module.bias)
    return net


class KHSubsonicFixedMachPINN(nn.Module):
    """Fixed-Mach network: (xi, normalized alpha) -> mode, alpha -> positive c_i.

    P1/P2 use the Riccati representation, for which the two mode outputs are
    kappa=Re(p_y/p) and q=Im(p_y/p).  The phase velocity convention is c=i*c_i.
    """
    def __init__(
        self, *, alpha_min: float, alpha_max: float, mach: float = 0.5,
        hidden_dim: int = 128, mode_hidden_dim: int | None = None,
        ci_hidden_dim: int | None = None, mode_depth: int = 4, ci_depth: int = 2,
        activation: str = "tanh", fourier_features: int = 0,
        fourier_scale: float = 2.0, initial_ci: float = 0.2,
        mapping_scale: float = 3.0, trainable_mapping_scale: bool = False,
        enforce_mode_symmetry: bool = False, mode_representation: str = "riccati",
        mode_experts: int = 2, alpha_split_threshold: float | None = 0.4,
        fixed_scalar_ci: bool = False,
    ):
        super().__init__()
        if alpha_max < alpha_min:
            raise ValueError("alpha_max must be >= alpha_min")
        if initial_ci <= 0 or mapping_scale <= 0:
            raise ValueError("initial_ci and mapping_scale must be positive")
        if mode_representation not in {"cartesian", "amplitude_phase", "log_amplitude_phase", "riccati", "first_order_real"}:
            raise ValueError(f"unsupported mode_representation={mode_representation!r}")
        if mode_experts not in {1, 2}:
            raise ValueError("mode_experts must be 1 or 2")
        self.alpha_min=float(alpha_min); self.alpha_max=float(alpha_max); self.mach=float(mach)
        self.enforce_mode_symmetry=bool(enforce_mode_symmetry)
        self.mode_representation=str(mode_representation); self.fixed_scalar_ci=bool(fixed_scalar_ci)
        self.mode_experts=int(mode_experts)
        if self.mode_experts == 2 and alpha_split_threshold is None:
            alpha_split_threshold=0.5*(self.alpha_min+self.alpha_max)
        self.alpha_split_threshold=None if alpha_split_threshold is None else float(alpha_split_threshold)
        mode_hidden_dim=int(hidden_dim if mode_hidden_dim is None else mode_hidden_dim)
        ci_hidden_dim=int(max(hidden_dim//2,1) if ci_hidden_dim is None else ci_hidden_dim)
        self.mode_fourier=FourierEncoding(2,fourier_features,fourier_scale) if fourier_features>0 else None
        mode_in=4*int(fourier_features) if fourier_features>0 else 2
        mode_out=4 if self.mode_representation=="first_order_real" else 2
        self.mode_nets=nn.ModuleList([build_mlp(mode_in,mode_out,hidden_dim=mode_hidden_dim,depth=mode_depth,activation=activation) for _ in range(self.mode_experts)])
        # Deliberate alias retained for consumers/checkpoints that used mode_net.*.
        self.mode_net=self.mode_nets[0]
        initial_raw_ci=torch.log(torch.expm1(torch.tensor(float(initial_ci))))
        self.raw_ci_bias=nn.Parameter(initial_raw_ci.view(1))
        self.ci_net=None if self.fixed_scalar_ci else build_mlp(1,1,hidden_dim=ci_hidden_dim,depth=ci_depth,activation=activation)
        initial_raw_L=torch.log(torch.expm1(torch.tensor(float(mapping_scale))))
        if trainable_mapping_scale:
            self.raw_L=nn.Parameter(initial_raw_L.view(1))
        else:
            self.register_buffer("raw_L",initial_raw_L.view(1))

    def normalize_alpha(self, alpha: torch.Tensor) -> torch.Tensor:
        # Frozen P1 is degenerate (alpha_min==alpha_max); historical alternative maps it to -1.
        span=max(self.alpha_max-self.alpha_min,1e-8)
        return 2.0*(alpha-self.alpha_min)/span-1.0

    def encode_mode_inputs(self, xi: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        features=torch.cat([xi,self.normalize_alpha(alpha)],dim=-1)
        return features if self.mode_fourier is None else self.mode_fourier(features)

    def _forward_mode_raw(self, features: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        if self.mode_experts==1:
            return self.mode_nets[0](features)
        output_dim=4 if self.mode_representation=="first_order_real" else 2
        out=torch.empty(features.shape[0],output_dim,dtype=features.dtype,device=features.device)
        left=alpha[:,0] <= float(self.alpha_split_threshold)
        if torch.any(left): out[left]=self.mode_nets[0](features[left])
        if torch.any(~left): out[~left]=self.mode_nets[1](features[~left])
        return out

    def decode_mode_outputs(self, xi: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        if self.mode_representation in {"cartesian","riccati"}:
            if not self.enforce_mode_symmetry: return raw
            return torch.cat([raw[:,0:1],raw[:,1:2]*torch.sign(xi)],dim=-1)
        if self.mode_representation=="first_order_real":
            if not self.enforce_mode_symmetry: return raw
            return torch.cat([raw[:,0:1],raw[:,1:2]*torch.sign(xi),raw[:,2:3]*torch.sign(xi),raw[:,3:4]],dim=-1)
        amp=F.softplus(raw[:,0:1])+1e-6 if self.mode_representation=="amplitude_phase" else torch.exp(torch.clamp(raw[:,0:1],-20.0,20.0))
        phase=raw[:,1:2]*(torch.sign(xi) if self.enforce_mode_symmetry else 1.0)
        return torch.cat([amp*torch.cos(phase),amp*torch.sin(phase)],dim=-1)

    def forward(self, xi: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        xi_in=torch.abs(xi) if self.enforce_mode_symmetry else xi
        return self.decode_mode_outputs(xi,self._forward_mode_raw(self.encode_mode_inputs(xi_in,alpha),alpha))

    def get_ci(self, alpha: torch.Tensor) -> torch.Tensor:
        if self.fixed_scalar_ci:
            return (F.softplus(self.raw_ci_bias)+1e-6).expand_as(alpha)
        return F.softplus(self.ci_net(self.normalize_alpha(alpha))+self.raw_ci_bias)+1e-6

    def get_complex_phase_velocity(self, alpha: torch.Tensor) -> torch.Tensor:
        ci=self.get_ci(alpha)
        return torch.complex(torch.zeros_like(ci),ci)

    def get_mapping_scale(self) -> torch.Tensor:
        return F.softplus(self.raw_L)+1e-6

    def predict(self, xi: torch.Tensor, alpha: torch.Tensor) -> dict[str, torch.Tensor]:
        mode=self(xi,alpha); ci=self.get_ci(alpha)
        result={"mode":mode,"ci":ci,"c":torch.complex(torch.zeros_like(ci),ci)}
        if self.mode_representation=="riccati":
            result.update({"kappa":mode[:,0:1],"q":mode[:,1:2],"gamma":torch.complex(mode[:,0:1],mode[:,1:2])})
        return result


def _config_get(config: Mapping[str, Any] | object, key: str, default: Any=None) -> Any:
    if isinstance(config,Mapping): value=config.get(key,default)
    elif hasattr(config,"index"): value=config[key] if key in config.index else default
    else: value=getattr(config,key,default)
    if value is None:
        return default
    # pandas represents empty optional config cells as NaN.  Frozen audit
    # consumers pass a Series directly, so NaN must recover the declared
    # default instead of reaching int()/float() conversions.
    try:
        if math.isnan(float(value)):
            return default
    except (TypeError, ValueError):
        pass
    return value


def build_fixed_mach_model_from_config(config: Mapping[str, Any] | object) -> KHSubsonicFixedMachPINN:
    return KHSubsonicFixedMachPINN(
        alpha_min=float(_config_get(config,"alpha_min")),alpha_max=float(_config_get(config,"alpha_max")),mach=float(_config_get(config,"mach",0.5)),
        hidden_dim=int(_config_get(config,"hidden_dim",128)),mode_hidden_dim=_config_get(config,"mode_hidden_dim"),ci_hidden_dim=_config_get(config,"ci_hidden_dim"),
        mode_depth=int(_config_get(config,"mode_depth",4)),ci_depth=int(_config_get(config,"ci_depth",2)),activation=str(_config_get(config,"activation","tanh")),
        fourier_features=int(_config_get(config,"fourier_features",0)),fourier_scale=float(_config_get(config,"fourier_scale",2.0)),initial_ci=float(_config_get(config,"initial_ci",0.2)),
        mapping_scale=float(_config_get(config,"mapping_scale",3.0)),trainable_mapping_scale=bool(_config_get(config,"trainable_mapping_scale",False)),
        enforce_mode_symmetry=bool(_config_get(config,"enforce_mode_symmetry",False)),mode_representation=str(_config_get(config,"mode_representation","riccati")),
        mode_experts=int(_config_get(config,"mode_experts",2)),alpha_split_threshold=_config_get(config,"alpha_split_threshold",0.4),fixed_scalar_ci=bool(_config_get(config,"fixed_scalar_ci",False)))


def _unwrap_state_dict(payload: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    for key in ("model_state_dict","state_dict","model"):
        value=payload.get(key)
        if isinstance(value,Mapping): return value
    return payload


def load_fixed_mach_state_dict_compat(model: KHSubsonicFixedMachPINN, payload: Mapping[str, Any], *, strict: bool=True) -> None:
    state=dict(_unwrap_state_dict(payload))
    if state and all(k.startswith("module.") for k in state): state={k[7:]:v for k,v in state.items()}
    legacy=[k for k in state if k.startswith("mode_net.")]
    if legacy and not any(k.startswith("mode_nets.0.") for k in state):
        for key in legacy: state[f"mode_nets.0.{key[len('mode_net.'):]}"]=state[key]
    # Mirror modern keys into the deliberate alias when checkpoints contain only one spelling.
    for key in list(state):
        if key.startswith("mode_nets.0."):
            state.setdefault(f"mode_net.{key[len('mode_nets.0.'):]}",state[key])
    incompatible=model.load_state_dict(state,strict=False)
    missing=[k for k in incompatible.missing_keys if not k.startswith("mode_net.")]
    unexpected=[k for k in incompatible.unexpected_keys if not k.startswith("mode_net.")]
    if strict and (missing or unexpected):
        raise RuntimeError(f"incompatible checkpoint: missing={missing}, unexpected={unexpected}")


def state_dict_schema(model: KHSubsonicFixedMachPINN) -> dict[str, tuple[int,...]]:
    return {k:tuple(v.shape) for k,v in model.state_dict().items()}
