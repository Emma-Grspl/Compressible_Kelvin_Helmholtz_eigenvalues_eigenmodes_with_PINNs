"""RECONSTRUCTED_V1 P1/P2 trainer.

The implementation intentionally covers the frozen P1/P2 Riccati objective.
It refuses to silently invent classical anchors or audit metrics.  Expensive
training is never started by importing this module.
"""
from __future__ import annotations

import copy
import csv
import importlib
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

import torch
import torch.optim as optim

from kh_subsonic_pinn import KHSubsonicFixedMachPINN, build_fixed_mach_model_from_config, load_fixed_mach_state_dict_compat
from adapters.certified_residual import (
    pressure_ode_residual, riccati_boundary_loss_components,
    riccati_boundary_band_loss_components, riccati_center_constraints,
)

RECONSTRUCTION_ID="RECONSTRUCTED_V1"
EXPECTED_HISTORICAL_SHA256="20a7b2131711fbce8f66fc7a58de79ab34b02238dbfa0fd8c9351ddc60444c5c"


@dataclass
class KHSubsonicTrainingConfig:
    seed: int = 1234
    deterministic: bool = True
    mach: float = 0.5
    alpha_min: float = 0.05
    alpha_max: float = 0.85
    sampling_alpha_min: float | None = None
    sampling_alpha_max: float | None = None
    audit_alpha_min: float | None = None
    audit_alpha_max: float | None = None
    epochs: int = 5000
    learning_rate: float = 1e-3
    grad_clip_norm: float = 1.0
    hidden_dim: int = 128
    mode_hidden_dim: int | None = None
    ci_hidden_dim: int | None = None
    mode_depth: int = 4
    ci_depth: int = 2
    fixed_scalar_ci: bool = False
    freeze_ci: bool = False
    activation: str = "tanh"
    fourier_features: int = 0
    fourier_scale: float = 2.0
    initial_ci: float = 0.2
    mapping_scale: float = 3.0
    trainable_mapping_scale: bool = False
    n_interior: int = 512
    n_boundary: int = 64
    n_alpha_supervision: int = 128
    ci_supervision_fixed_alphas: tuple[float, ...] = ()
    n_anchor_alpha: int = 32
    n_norm_interior: int = 256
    n_reference_alpha: int = 81
    n_audit_alpha: int = 21
    n_mode_audit_alpha: int = 7
    n_mode_audit_y: int = 801
    audit_every: int = 250
    checkpoint_every: int = 500
    enable_classic_ci_supervision: bool = True
    external_ci_supervision_csv: str | None = None
    ci_window_csv: str | None = None
    enable_classic_mode_audit: bool = True
    stage_split_epoch: int = 0
    stage2_freeze_ci: bool = False
    stage2_ci_lr_scale: float = 1.0
    separate_branch_optimizers: bool = False
    detach_ci_in_mode_branch: bool = False
    ci_branch_lr: float | None = None
    mode_branch_lr: float | None = None
    stage1_w_ci_supervision: float | None = None
    stage2_w_ci_supervision: float | None = None
    stage1_neutral_fraction: float | None = None
    stage2_neutral_fraction: float | None = None
    focus_fraction: float = 0.6
    focus_half_width: float = 0.03
    low_alpha_sample_fraction: float = 0.0
    low_alpha_sample_threshold: float | None = None
    high_alpha_sample_fraction: float = 0.0
    high_alpha_sample_threshold: float | None = None
    neutral_fraction: float = 0.0
    ci_supervision_neutral_boost: float = 0.0
    neutral_half_width: float = 0.03
    error_threshold: float = 0.01
    mode_error_threshold: float = 0.12
    max_focus_points: int = 8
    anchor_strategy: str = "band"
    anchor_half_width: float = 0.12
    anchor_max_candidates: int = 257
    mode_center_fraction: float = 0.5
    mode_center_half_width: float = 0.3
    w_pde: float = 1.0
    w_bc: float = 10.0
    w_bc_kappa: float = 10.0
    w_bc_q: float = 10.0
    w_norm: float = 1.0
    w_integral_norm: float = 1.0
    w_phase: float = 1.0
    w_peak_slope: float = 0.0
    w_peak_curvature: float = 0.0
    w_loc_center: float = 0.0
    w_loc_spread: float = 0.0
    w_first_order_v_energy: float = 0.0
    w_first_order_amp_cap: float = 0.0
    first_order_amp_cap: float = 2.0
    w_ci_supervision: float = 5.0
    w_ci_window: float = 0.0
    w_ci_stability_outside: float = 0.0
    w_ci_neutrality: float = 0.0
    w_ci_low_alpha_zero: float = 0.0
    w_ci_smoothness: float = 0.0
    n_ci_spectral_grid: int = 129
    audit_ci_weight: float = 10.0
    audit_p_weight: float = 0.0
    audit_mode_weight: float = 1.0
    audit_env_weight: float = 1.0
    audit_phase_weight: float = 0.5
    audit_peak_weight: float = 0.25
    phase_mask_fraction: float = 0.15
    classic_n_points: int = 561
    classic_mapping_scale: float = 3.0
    classic_xi_max: float = 0.99
    classic_mode_supervision: bool = False
    classic_mode_supervision_alphas: tuple[float, ...] = ()
    classic_mode_supervision_every: int = 20
    classic_mode_supervision_n_xi: int = 257
    classic_mode_supervision_xi_min: float = -0.98
    classic_mode_supervision_xi_max: float = 0.98
    classic_mode_supervision_y_max: float = 8.0
    w_classic_mode_supervision: float = 0.0
    classic_full_mode_supervision: bool = False
    classic_full_mode_supervision_alphas: tuple[float, ...] = ()
    classic_full_mode_supervision_every: int = 20
    classic_full_mode_supervision_n_xi: int = 257
    classic_full_mode_supervision_xi_min: float = -0.98
    classic_full_mode_supervision_xi_max: float = 0.98
    classic_full_mode_supervision_y_max: float = 8.0
    w_classic_full_mode_supervision: float = 0.0
    classic_balanced_full_mode_supervision: bool = False
    classic_balanced_full_mode_supervision_alphas: tuple[float, ...] = ()
    classic_balanced_full_mode_supervision_every: int = 20
    classic_balanced_full_mode_supervision_n_xi: int = 257
    classic_balanced_full_mode_supervision_xi_min: float = -0.98
    classic_balanced_full_mode_supervision_xi_max: float = 0.98
    classic_balanced_full_mode_supervision_y_max: float = 8.0
    classic_balanced_full_mode_supervision_center_y_max: float = 4.0
    classic_balanced_full_mode_l2_weight: float = 1.0
    classic_balanced_full_mode_overlap_weight: float = 2.0
    classic_balanced_full_mode_rho_weight: float = 1.0
    classic_balanced_full_mode_u_weight: float = 0.15
    classic_balanced_full_mode_v_weight: float = 1.0
    classic_balanced_full_mode_p_weight: float = 1.0
    w_classic_balanced_full_mode_supervision: float = 0.0
    enforce_mode_symmetry: bool = False
    mode_representation: str = "cartesian"
    mode_experts: int = 1
    alpha_split_threshold: float = 0.4
    riccati_anchor_supervision: bool = False
    riccati_anchor_n_xi: int = 97
    riccati_anchor_every: int = 20
    riccati_anchor_alphas: tuple[float, ...] = ()
    w_riccati_anchor: float = 1.0
    w_q_supervision: float = 0.0
    q_supervision_n_xi: int = 97
    q_supervision_every: int = 20
    q_supervision_alpha_count: int = 6
    q_supervision_alphas: tuple[float, ...] = ()
    w_riccati_gamma_supervision: float = 0.0
    riccati_gamma_n_xi: int = 97
    riccati_gamma_every: int = 20
    riccati_gamma_alpha_count: int = 6
    riccati_gamma_alphas: tuple[float, ...] = ()
    w_riccati_center_kappa: float = 0.0
    w_riccati_center_peak: float = 0.0
    w_riccati_boundary_band_kappa: float = 0.0
    w_riccati_boundary_band_q: float = 0.0
    riccati_center_xi: float = 0.0
    riccati_boundary_band_points: int = 0
    riccati_boundary_band_start: float = 0.94
    riccati_boundary_band_end: float = 0.995
    w_riccati_shooting_match: float = 0.0
    w_riccati_shooting_path: float = 0.0
    w_riccati_ci_local_min: float = 0.0
    riccati_shooting_steps: int = 256
    riccati_shooting_xi_boundary: float = 0.995
    riccati_shooting_match_start_epoch: int = 0
    riccati_shooting_path_points: int = 33
    riccati_shooting_path_xi_boundary: float = 0.94
    riccati_shooting_path_start_epoch: int = 0
    riccati_shooting_path_every: int = 1
    riccati_ci_local_min_start_epoch: int = 0
    riccati_ci_local_min_delta_abs: float = 0.005
    riccati_ci_local_min_delta_rel: float = 0.05
    riccati_ci_local_min_margin: float = 0.0
    mode_low_alpha_threshold: float = 0.25
    mode_low_alpha_weight: float = 1.0
    mode_low_alpha_audit_fraction: float = 0.6
    mode_high_alpha_threshold: float | None = None
    mode_high_alpha_weight: float = 1.0
    mode_high_alpha_audit_fraction: float = 0.0
    initial_model_path: str | None = None
    initial_model_strict: bool = True
    output_dir: str = "model_saved/kh_subsonic_fixed_mach"
    device: str = "cpu"


@dataclass
class TrainingBatch:
    xi_interior: torch.Tensor
    alpha_interior: torch.Tensor
    xi_left: torch.Tensor
    xi_right: torch.Tensor
    alpha_boundary: torch.Tensor
    alpha_constraints: torch.Tensor


@dataclass
class AnchorTargets:
    alpha: torch.Tensor
    xi: torch.Tensor
    ci: torch.Tensor
    kappa: torch.Tensor
    q: torch.Tensor

    @classmethod
    def from_csv(cls, path: str | Path, *, device: torch.device, dtype: torch.dtype=torch.float32) -> "AnchorTargets":
        rows=list(csv.DictReader(Path(path).open(newline="",encoding="utf-8")))
        required={"alpha","xi","ci","kappa","q"}
        if not rows or not required.issubset(rows[0]): raise ValueError(f"anchor CSV requires columns {sorted(required)}")
        def col(name): return torch.tensor([[float(r[name])] for r in rows],device=device,dtype=dtype)
        return cls(alpha=col("alpha"),xi=col("xi"),ci=col("ci"),kappa=col("kappa"),q=col("q"))


class MissingScientificEvidence(RuntimeError):
    pass


class TrainingHistory(list):
    def to_csv(self,path: str | Path,index: bool=False) -> None:
        del index
        fields=[]
        for row in self:
            for key in row:
                if key not in fields: fields.append(key)
        with Path(path).open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(self)


def set_reproducible_seed(seed: int, deterministic: bool) -> None:
    random.seed(int(seed)); torch.manual_seed(int(seed))
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(int(seed))
    if deterministic:
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends,"cudnn"):
            torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True


def frozen_protocol_name(cfg: KHSubsonicTrainingConfig) -> str:
    if cfg.mach==0.5 and cfg.alpha_min==0.5 and cfg.alpha_max==0.5: return "P1"
    if cfg.mach==0.5 and cfg.alpha_min==0.1 and cfg.alpha_max==0.8: return "P2"
    raise ValueError("configuration is outside frozen P1/P2 scope")


def validate_frozen_protocol(cfg: KHSubsonicTrainingConfig, *, allow_smoke_epochs: bool=False) -> str:
    protocol=frozen_protocol_name(cfg)
    errors=[]
    if not allow_smoke_epochs and cfg.epochs!=20000: errors.append("epochs must be 20000")
    if cfg.hidden_dim!=160 or cfg.mode_depth!=4 or cfg.ci_depth!=2: errors.append("network must be hidden=160, mode_depth=4, ci_depth=2")
    if cfg.activation!="tanh" or cfg.fourier_features!=0: errors.append("activation/Fourier contract violated")
    if cfg.mode_representation!="riccati" or cfg.mode_experts!=2 or cfg.alpha_split_threshold!=0.4: errors.append("Riccati/two-expert contract violated")
    if cfg.learning_rate!=1e-3 or cfg.grad_clip_norm!=1.0: errors.append("optimizer contract violated")
    if cfg.mapping_scale!=3.0 or cfg.trainable_mapping_scale or cfg.fixed_scalar_ci or cfg.freeze_ci: errors.append("spectral/mapping contract violated")
    if cfg.n_interior!=512 or cfg.n_boundary!=64 or cfg.mode_center_fraction!=1.0 or cfg.mode_center_half_width!=0.3: errors.append("sampling contract violated")
    if cfg.w_pde!=1.0 or cfg.w_bc_kappa!=10.0 or cfg.w_bc_q!=20.0: errors.append("PDE/boundary weights violated")
    if (cfg.w_riccati_center_kappa,cfg.w_riccati_center_peak)!=(5.0,2.0): errors.append("Riccati center weights violated")
    if (cfg.w_riccati_boundary_band_kappa,cfg.w_riccati_boundary_band_q)!=(2.0,8.0): errors.append("Riccati boundary-band weights violated")
    if cfg.riccati_boundary_band_points!=32 or cfg.riccati_boundary_band_start!=0.94 or cfg.riccati_boundary_band_end!=0.995: errors.append("Riccati boundary-band grid violated")
    if protocol=="P1":
        if cfg.w_ci_supervision!=0 or cfg.w_riccati_gamma_supervision!=0: errors.append("P1 must be physics-only")
        if cfg.w_ci_smoothness!=0.5 or cfg.enable_classic_ci_supervision: errors.append("P1 spectral regularization violated")
    else:
        anchors=(0.1,0.287,0.52,0.8)
        if tuple(cfg.ci_supervision_fixed_alphas)!=anchors or tuple(cfg.riccati_gamma_alphas)!=anchors: errors.append("P2 anchor positions violated")
        if (cfg.w_ci_supervision,cfg.w_riccati_gamma_supervision) not in {(0.0,0.0),(5.0,1.0)}: errors.append("P2 variant weights violated")
        if cfg.w_ci_smoothness!=0.0 or not cfg.enable_classic_ci_supervision: errors.append("P2 spectral contract violated")
        if cfg.riccati_gamma_every!=1 or cfg.riccati_gamma_n_xi!=97 or cfg.riccati_gamma_alpha_count!=4: errors.append("P2 gamma-anchor grid violated")
    if errors: raise ValueError("; ".join(errors))
    return protocol


def _uniform(n: int, low: float, high: float, *, device: torch.device, requires_grad: bool=False) -> torch.Tensor:
    x=low+(high-low)*torch.rand(int(n),1,device=device)
    return x.requires_grad_(requires_grad)


def sample_training_batch(cfg: KHSubsonicTrainingConfig, *, device: torch.device) -> TrainingBatch:
    # Frozen P1/P2 have focus/low/high/neutral fractions equal to zero.
    if any(float(x)!=0.0 for x in (cfg.focus_fraction,cfg.low_alpha_sample_fraction,cfg.high_alpha_sample_fraction,cfg.neutral_fraction)):
        raise MissingScientificEvidence("adaptive sampling outside frozen P1/P2 zero-fraction protocol is not reconstructed")
    xi=_uniform(cfg.n_interior,-cfg.mode_center_half_width,cfg.mode_center_half_width,device=device,requires_grad=True)
    alpha=_uniform(cfg.n_interior,cfg.alpha_min,cfg.alpha_max,device=device)
    xi_left=torch.full((cfg.n_boundary,1),-0.995,device=device,requires_grad=True)
    xi_right=torch.full((cfg.n_boundary,1),0.995,device=device,requires_grad=True)
    alpha_b=_uniform(cfg.n_boundary,cfg.alpha_min,cfg.alpha_max,device=device)
    alpha_c=_uniform(cfg.n_anchor_alpha,cfg.alpha_min,cfg.alpha_max,device=device)
    return TrainingBatch(xi,alpha,xi_left,xi_right,alpha_b,alpha_c)


def _zero(model: torch.nn.Module) -> torch.Tensor:
    return next(model.parameters()).sum()*0.0


def compute_loss_terms(model: KHSubsonicFixedMachPINN, cfg: KHSubsonicTrainingConfig, batch: TrainingBatch, anchors: AnchorTargets|None=None) -> dict[str,torch.Tensor]:
    if cfg.mode_representation!="riccati": raise MissingScientificEvidence("only frozen P1/P2 Riccati representation is reconstructed")
    rr,ri,_=pressure_ode_residual(model,batch.xi_interior,batch.alpha_interior,cfg.mach)
    pde=torch.mean(rr.square()+ri.square())
    bc_k,bc_q=riccati_boundary_loss_components(model,batch.xi_left,batch.xi_right,batch.alpha_boundary)
    center_k,center_peak=riccati_center_constraints(model,batch.alpha_constraints,center_xi=cfg.riccati_center_xi)
    band_k,band_q=riccati_boundary_band_loss_components(model,batch.alpha_constraints,n_points=cfg.riccati_boundary_band_points,xi_start=cfg.riccati_boundary_band_start,xi_end=cfg.riccati_boundary_band_end)
    ci_sup=_zero(model);gamma_sup=_zero(model);ci_smooth=_zero(model)
    if cfg.w_ci_supervision>0 or cfg.w_riccati_gamma_supervision>0:
        if anchors is None: raise MissingScientificEvidence("hybrid P2 requires certified alpha/xi/ci/kappa/q anchor targets")
        if cfg.w_ci_supervision>0: ci_sup=torch.mean((model.get_ci(anchors.alpha)-anchors.ci).square())
        if cfg.w_riccati_gamma_supervision>0:
            pred=model(anchors.xi,anchors.alpha)
            weight=torch.where(anchors.alpha < cfg.mode_low_alpha_threshold,float(cfg.mode_low_alpha_weight),1.0)
            gamma_sup=torch.mean(weight*((pred[:,0:1]-anchors.kappa).square()+(pred[:,1:2]-anchors.q).square()))
    if cfg.w_ci_smoothness>0 and cfg.alpha_max>cfg.alpha_min:
        a=torch.linspace(cfg.alpha_min,cfg.alpha_max,cfg.n_ci_spectral_grid,device=batch.alpha_interior.device).view(-1,1).requires_grad_(True)
        ci=model.get_ci(a);dci=torch.autograd.grad(ci,a,torch.ones_like(ci),create_graph=True)[0];ci_smooth=torch.mean(dci.square())
    total=(cfg.w_pde*pde + cfg.w_bc_kappa*bc_k + cfg.w_bc_q*bc_q + cfg.w_riccati_center_kappa*center_k +
           cfg.w_riccati_center_peak*center_peak + cfg.w_riccati_boundary_band_kappa*band_k +
           cfg.w_riccati_boundary_band_q*band_q + cfg.w_ci_supervision*ci_sup +
           cfg.w_riccati_gamma_supervision*gamma_sup + cfg.w_ci_smoothness*ci_smooth)
    return {"total":total,"pde":pde,"bc_kappa":bc_k,"bc_q":bc_q,"center_kappa":center_k,"center_peak":center_peak,
            "boundary_band_kappa":band_k,"boundary_band_q":band_q,"ci_supervision":ci_sup,"gamma_supervision":gamma_sup,"ci_smoothness":ci_smooth}


def training_step(model: KHSubsonicFixedMachPINN, optimizer: optim.Optimizer, cfg: KHSubsonicTrainingConfig, *, anchors: AnchorTargets|None=None) -> dict[str,float]:
    model.train();optimizer.zero_grad(set_to_none=True);batch=sample_training_batch(cfg,device=next(model.parameters()).device)
    terms=compute_loss_terms(model,cfg,batch,anchors)
    if not torch.isfinite(terms["total"]): raise FloatingPointError("non-finite reconstructed P1/P2 loss")
    terms["total"].backward();grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip_norm);optimizer.step()
    value={k:float(v.detach().cpu()) for k,v in terms.items()}
    zero=0.0
    alpha_mid=torch.tensor([[0.5*(cfg.alpha_min+cfg.alpha_max)]],device=next(model.parameters()).device)
    return {
        "loss":value["total"],"loss_pde":value["pde"],
        "loss_bc":cfg.w_bc_kappa*value["bc_kappa"]+cfg.w_bc_q*value["bc_q"],
        "loss_bc_kappa":value["bc_kappa"],"loss_bc_q":value["bc_q"],
        "loss_norm":zero,"loss_integral_norm":zero,"loss_phase":zero,
        "loss_peak_slope":zero,"loss_peak_curvature":zero,"loss_loc_center":zero,"loss_loc_spread":zero,
        "loss_first_order_v_energy":zero,"loss_first_order_amp_cap":zero,
        "loss_classic_mode_supervision":zero,"loss_classic_full_mode_supervision":zero,
        "loss_classic_balanced_full_mode_supervision":zero,"loss_riccati_anchor":zero,"loss_q_supervision":zero,
        "loss_riccati_gamma_supervision":value["gamma_supervision"],
        "loss_riccati_center_kappa":value["center_kappa"],"loss_riccati_center_peak":value["center_peak"],
        "loss_riccati_boundary_band_kappa":value["boundary_band_kappa"],
        "loss_riccati_boundary_band_q":value["boundary_band_q"],
        "loss_riccati_shooting_match":zero,"loss_riccati_shooting_path":zero,"loss_riccati_ci_local_min":zero,
        "loss_ci_stability_outside":zero,"loss_ci_neutrality":zero,"loss_ci_low_alpha_zero":zero,
        "loss_ci_smoothness":value["ci_smoothness"],"loss_ci_window":zero,"loss_ci_supervision":value["ci_supervision"],
        "grad_norm_ci":float(grad_norm),"grad_norm_mode":float(grad_norm),
        "stage_w_ci_supervision":float(cfg.w_ci_supervision),"stage_neutral_fraction":float(cfg.neutral_fraction),
        "ci_supervision_neutral_fraction":float(cfg.neutral_fraction+max(cfg.ci_supervision_neutral_boost,0.0)),
        "stage2_started":0,"mapping_scale":float(model.get_mapping_scale().detach().cpu()),
        "ci_mid":float(model.get_ci(alpha_mid).detach().cpu()),
    }


def safe_torch_save(state: Mapping[str,torch.Tensor], path: str|Path) -> None:
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(state),path,_use_new_zipfile_serialization=False)


def _resolve_external_evidence(cfg: KHSubsonicTrainingConfig, anchors: AnchorTargets|None, audit_callback):
    """Resolve opt-in adapters without changing the frozen launcher signatures."""
    if anchors is None:
        anchor_csv=os.environ.get("P12_CERTIFIED_ANCHORS_CSV")
        if anchor_csv:
            anchors=AnchorTargets.from_csv(anchor_csv,device=torch.device(cfg.device))
    if audit_callback is None:
        callback_spec=os.environ.get("P12_AUDIT_CALLBACK")
        if callback_spec:
            if ":" not in callback_spec:
                raise ValueError("P12_AUDIT_CALLBACK must be module:function")
            module_name,function_name=callback_spec.split(":",1)
            audit_callback=getattr(importlib.import_module(module_name),function_name)
            if not callable(audit_callback):
                raise TypeError(f"P12_AUDIT_CALLBACK is not callable: {callback_spec}")
    return anchors,audit_callback


def train_fixed_mach_subsonic_pinn(cfg: KHSubsonicTrainingConfig, *, anchors: AnchorTargets|None=None, audit_callback: Callable[[KHSubsonicFixedMachPINN,int],Mapping[str,float]]|None=None):
    validate_frozen_protocol(cfg)
    anchors,audit_callback=_resolve_external_evidence(cfg,anchors,audit_callback)
    if cfg.enable_classic_mode_audit and audit_callback is None:
        raise MissingScientificEvidence("frozen best-model selection requires the historical classical audit callback")
    if (cfg.w_ci_supervision>0 or cfg.w_riccati_gamma_supervision>0) and anchors is None:
        raise MissingScientificEvidence("hybrid P2 requires certified anchor targets")
    set_reproducible_seed(cfg.seed,cfg.deterministic);device=torch.device(cfg.device)
    model=build_fixed_mach_model_from_config(cfg).to(device);model.mach=float(cfg.mach)
    if cfg.initial_model_path:
        payload=torch.load(cfg.initial_model_path,map_location=device);load_fixed_mach_state_dict_compat(model,payload,strict=cfg.initial_model_strict)
    optimizer=optim.Adam(model.parameters(),lr=cfg.learning_rate);history=TrainingHistory();best=None;best_metric=float("inf")
    for epoch in range(1,cfg.epochs+1):
        record={"epoch":epoch,**training_step(model,optimizer,cfg,anchors=anchors)}
        if audit_callback is not None and (epoch==1 or epoch%cfg.audit_every==0):
            audit=dict(audit_callback(model,epoch));record.update(audit);metric=float(audit["audit_checkpoint_metric"])
        else: metric=record["loss"]
        improved=metric<best_metric
        if improved:best_metric=metric;best={k:v.detach().clone() for k,v in model.state_dict().items()}
        history.append(record)
        if improved:safe_torch_save(best,Path(cfg.output_dir)/"model_best.pt")
        if cfg.checkpoint_every>0 and epoch%cfg.checkpoint_every==0:
            safe_torch_save(model.state_dict(),Path(cfg.output_dir)/f"checkpoint_epoch_{epoch}.pt");history.to_csv(Path(cfg.output_dir)/"history.csv")
    if best is not None:model.load_state_dict(best)
    return model,history


def save_training_artifacts(model: KHSubsonicFixedMachPINN, history, cfg: KHSubsonicTrainingConfig) -> None:
    out=Path(cfg.output_dir);out.mkdir(parents=True,exist_ok=True);safe_torch_save(model.state_dict(),out/"model_best.pt")
    history.to_csv(out/"history.csv",index=False)
    with (out/"config.csv").open("w",newline="",encoding="utf-8") as f:
        row=asdict(cfg);w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
