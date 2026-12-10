#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys


PART_I_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PART_I_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.training.kh_subsonic_trainer import (  # noqa: E402
    KHSubsonicTrainingConfig,
    save_training_artifacts,
    train_fixed_mach_subsonic_pinn,
)


EXPERIMENT_ROOT = PART_I_ROOT / "experiments/article_redesign/P1_single_point_physics_only"


def build_p1_config(
    *,
    seed: int,
    device: str,
    deterministic: bool,
    output_dir: Path,
) -> KHSubsonicTrainingConfig:
    """Retained Phase-A physics-only configuration at M=alpha=0.5."""
    return KHSubsonicTrainingConfig(
        seed=int(seed),
        deterministic=bool(deterministic),
        mach=0.5,
        alpha_min=0.5,
        alpha_max=0.5,
        epochs=20000,
        learning_rate=1e-3,
        grad_clip_norm=1.0,
        hidden_dim=160,
        mode_depth=4,
        ci_depth=2,
        fixed_scalar_ci=False,
        freeze_ci=False,
        activation="tanh",
        fourier_features=0,
        fourier_scale=2.0,
        initial_ci=0.2,
        mapping_scale=3.0,
        trainable_mapping_scale=False,
        n_interior=512,
        n_boundary=64,
        n_alpha_supervision=128,
        n_anchor_alpha=32,
        n_norm_interior=256,
        n_reference_alpha=121,
        n_audit_alpha=31,
        n_mode_audit_alpha=11,
        n_mode_audit_y=801,
        audit_every=100,
        checkpoint_every=500,
        enable_classic_ci_supervision=False,
        enable_classic_mode_audit=True,
        stage_split_epoch=0,
        stage2_freeze_ci=False,
        stage2_ci_lr_scale=1.0,
        separate_branch_optimizers=False,
        detach_ci_in_mode_branch=False,
        focus_fraction=0.0,
        focus_half_width=0.03,
        low_alpha_sample_fraction=0.0,
        high_alpha_sample_fraction=0.0,
        neutral_fraction=0.0,
        ci_supervision_neutral_boost=0.0,
        neutral_half_width=0.03,
        error_threshold=0.01,
        mode_error_threshold=0.12,
        max_focus_points=8,
        anchor_strategy="band",
        anchor_half_width=0.12,
        anchor_max_candidates=257,
        mode_center_fraction=1.0,
        mode_center_half_width=0.3,
        w_pde=1.0,
        w_bc=10.0,
        w_bc_kappa=10.0,
        w_bc_q=20.0,
        w_norm=1.0,
        w_integral_norm=1.0,
        w_phase=1.0,
        w_peak_slope=0.0,
        w_peak_curvature=0.0,
        w_loc_center=0.0,
        w_loc_spread=0.0,
        w_first_order_v_energy=0.0,
        w_first_order_amp_cap=0.0,
        w_ci_supervision=0.0,
        w_ci_window=0.0,
        w_ci_stability_outside=0.0,
        w_ci_neutrality=0.0,
        w_ci_low_alpha_zero=0.0,
        w_ci_smoothness=0.5,
        n_ci_spectral_grid=129,
        audit_ci_weight=10.0,
        audit_p_weight=0.0,
        audit_mode_weight=1.0,
        audit_env_weight=1.0,
        audit_phase_weight=0.5,
        audit_peak_weight=0.25,
        phase_mask_fraction=0.15,
        classic_n_points=561,
        classic_mapping_scale=3.0,
        classic_xi_max=0.99,
        classic_mode_supervision=False,
        w_classic_mode_supervision=0.0,
        classic_full_mode_supervision=False,
        w_classic_full_mode_supervision=0.0,
        classic_balanced_full_mode_supervision=False,
        w_classic_balanced_full_mode_supervision=0.0,
        enforce_mode_symmetry=False,
        mode_representation="riccati",
        mode_experts=2,
        alpha_split_threshold=0.4,
        riccati_anchor_supervision=False,
        w_riccati_anchor=0.0,
        w_q_supervision=0.0,
        w_riccati_gamma_supervision=0.0,
        w_riccati_center_kappa=5.0,
        w_riccati_center_peak=2.0,
        w_riccati_boundary_band_kappa=2.0,
        w_riccati_boundary_band_q=8.0,
        riccati_center_xi=0.0,
        riccati_boundary_band_points=32,
        riccati_boundary_band_start=0.94,
        riccati_boundary_band_end=0.995,
        w_riccati_shooting_match=0.0,
        w_riccati_shooting_path=0.0,
        w_riccati_ci_local_min=0.0,
        mode_low_alpha_threshold=0.25,
        mode_low_alpha_weight=2.0,
        mode_low_alpha_audit_fraction=0.65,
        initial_model_path=None,
        output_dir=str(output_dir),
        device=str(device),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="P1: retained Phase-A Riccati physics-only PINN at M=0.5, alpha=0.5."
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = EXPERIMENT_ROOT / "runs" / f"seed_{args.seed}"
    cfg = build_p1_config(
        seed=args.seed,
        device=args.device,
        deterministic=args.deterministic,
        output_dir=output_dir,
    )
    model, history = train_fixed_mach_subsonic_pinn(cfg)
    save_training_artifacts(model, history, cfg)
    print(f"P1 artifacts written to {output_dir}")


if __name__ == "__main__":
    main()
