#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import asdict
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


EXPERIMENT_ROOT = (
    PART_I_ROOT
    / "experiments/article_redesign/P2_fixed_mach_alpha_sweep"
)

ANCHOR_ALPHAS = (
    0.1,
    0.287,
    0.52,
    0.8,
)


def build_p2_config(
    *,
    variant: str,
    seed: int,
    device: str,
    deterministic: bool,
    epochs: int,
    output_dir: Path,
) -> KHSubsonicTrainingConfig:

    if variant not in {
        "physics_only",
        "hybrid",
    }:
        raise ValueError(
            f"Unsupported variant={variant!r}"
        )

    # --------------------------------------------------------------
    # The ONLY training-objective differences between variants.
    # --------------------------------------------------------------

    if variant == "physics_only":
        w_ci_supervision = 0.0
        w_gamma_supervision = 0.0

    else:
        w_ci_supervision = 5.0
        w_gamma_supervision = 1.0

    # --------------------------------------------------------------
    # Common P2 protocol.
    # --------------------------------------------------------------

    return KHSubsonicTrainingConfig(
        seed=int(seed),
        deterministic=bool(deterministic),

        mach=0.5,

        alpha_min=0.1,
        alpha_max=0.8,

        epochs=int(epochs),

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

        # ----------------------------------------------------------
        # Sampling
        # ----------------------------------------------------------

        n_interior=512,
        n_boundary=64,

        # Both variants expose exactly the same four classical
        # spectral positions. Their loss weight is zero in
        # physics-only.
        n_alpha_supervision=4,
        ci_supervision_fixed_alphas=ANCHOR_ALPHAS,

        n_anchor_alpha=32,
        n_norm_interior=256,

        n_reference_alpha=121,
        n_audit_alpha=31,

        n_mode_audit_alpha=11,
        n_mode_audit_y=801,

        audit_every=100,
        checkpoint_every=500,

        # Keep the same reference path available in both variants.
        # Physics-only remains physics-only because w_ci=0.
        enable_classic_ci_supervision=True,

        enable_classic_mode_audit=True,

        # ----------------------------------------------------------
        # Fully joint training from epoch 1.
        # No Stage 0 / Stage 1.
        # ----------------------------------------------------------

        stage_split_epoch=0,

        stage2_freeze_ci=False,
        stage2_ci_lr_scale=1.0,

        separate_branch_optimizers=False,
        detach_ci_in_mode_branch=False,

        # ----------------------------------------------------------
        # Alpha sampling
        # ----------------------------------------------------------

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

        # Retained Phase-A PDE sampling:
        # all interior xi in the central mapped window.
        mode_center_fraction=1.0,
        mode_center_half_width=0.3,

        # ----------------------------------------------------------
        # Physics loss
        # ----------------------------------------------------------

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

        # ----------------------------------------------------------
        # Spectral supervision
        # ----------------------------------------------------------

        w_ci_supervision=w_ci_supervision,

        w_ci_window=0.0,
        w_ci_stability_outside=0.0,
        w_ci_neutrality=0.0,

        # Retained parametric low-alpha prior.
        # Unlike P1 single-point, this is legitimate here.
        w_ci_low_alpha_zero=0.0,

        w_ci_smoothness=0.0,
        n_ci_spectral_grid=129,

        # ----------------------------------------------------------
        # Audit
        # ----------------------------------------------------------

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

        # ----------------------------------------------------------
        # Disable every historical modal-supervision path except
        # the explicit Riccati gamma anchors below.
        # ----------------------------------------------------------

        classic_mode_supervision=False,
        w_classic_mode_supervision=0.0,

        classic_full_mode_supervision=False,
        w_classic_full_mode_supervision=0.0,

        classic_balanced_full_mode_supervision=False,
        w_classic_balanced_full_mode_supervision=0.0,

        # ----------------------------------------------------------
        # Riccati model
        # ----------------------------------------------------------

        enforce_mode_symmetry=False,

        mode_representation="riccati",

        mode_experts=2,
        alpha_split_threshold=0.4,

        riccati_anchor_supervision=False,
        w_riccati_anchor=0.0,

        w_q_supervision=0.0,

        # ----------------------------------------------------------
        # P2 modal anchors: direct gamma = kappa + i q
        # ----------------------------------------------------------

        w_riccati_gamma_supervision=w_gamma_supervision,

        riccati_gamma_n_xi=97,

        # Apply the declared hybrid objective every epoch.
        riccati_gamma_every=1,

        riccati_gamma_alpha_count=4,
        riccati_gamma_alphas=ANCHOR_ALPHAS,

        # ----------------------------------------------------------
        # Retained Riccati physics constraints
        # ----------------------------------------------------------

        w_riccati_center_kappa=5.0,
        w_riccati_center_peak=2.0,

        w_riccati_boundary_band_kappa=2.0,
        w_riccati_boundary_band_q=8.0,

        riccati_center_xi=0.0,

        riccati_boundary_band_points=32,
        riccati_boundary_band_start=0.94,
        riccati_boundary_band_end=0.995,

        # Absolutely no shooting objective in training.
        w_riccati_shooting_match=0.0,
        w_riccati_shooting_path=0.0,
        w_riccati_ci_local_min=0.0,

        # Equal modal-anchor weights.
        #
        # The gamma supervision helper uses this field directly.
        # Setting it to 1 removes the historical 2x weighting of
        # the low-alpha anchor.
        mode_low_alpha_threshold=0.25,
        mode_low_alpha_weight=1.0,

        mode_low_alpha_audit_fraction=0.65,

        initial_model_path=None,

        output_dir=str(output_dir),
        device=str(device),
    )


def assert_paired_configs(
    physics: KHSubsonicTrainingConfig,
    hybrid: KHSubsonicTrainingConfig,
) -> None:

    p = asdict(physics)
    h = asdict(hybrid)

    allowed_differences = {
        "w_ci_supervision",
        "w_riccati_gamma_supervision",
        "output_dir",
    }

    differences = {
        key: (p[key], h[key])
        for key in p
        if p[key] != h[key]
    }

    unexpected = (
        set(differences)
        - allowed_differences
    )

    if unexpected:
        raise RuntimeError(
            "P2 variants differ in unexpected fields: "
            f"{sorted(unexpected)}"
        )

    expected = {
        "w_ci_supervision",
        "w_riccati_gamma_supervision",
        "output_dir",
    }

    if set(differences) != expected:
        raise RuntimeError(
            "P2 paired-config contract failed. "
            f"Observed differences: {differences}"
        )

    if tuple(physics.ci_supervision_fixed_alphas) != ANCHOR_ALPHAS:
        raise RuntimeError(
            "Unexpected spectral anchor positions."
        )

    if tuple(hybrid.riccati_gamma_alphas) != ANCHOR_ALPHAS:
        raise RuntimeError(
            "Unexpected modal anchor positions."
        )

    print("Paired-config contract: PASS")
    print()
    print("Differences:")
    for key, values in differences.items():
        print(
            f"  {key}: "
            f"{values[0]!r} -> {values[1]!r}"
        )


def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        description=(
            "P2: fixed-Mach M=0.5 alpha sweep. "
            "Paired physics-only versus sparse "
            "spectral+Riccati-modal supervision."
        )
    )

    parser.add_argument(
        "--variant",
        choices=(
            "physics_only",
            "hybrid",
        ),
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20000,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
    )

    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--check-pair-only",
        action="store_true",
        help=(
            "Build physics-only and hybrid configs, "
            "verify that only the declared anchor weights "
            "differ, then exit without training."
        ),
    )

    return parser


def main() -> None:

    args = build_parser().parse_args()

    physics_dir = (
        EXPERIMENT_ROOT
        / "runs"
        / "physics_only"
        / f"seed_{args.seed}"
    )

    hybrid_dir = (
        EXPERIMENT_ROOT
        / "runs"
        / "hybrid"
        / f"seed_{args.seed}"
    )

    cfg_physics = build_p2_config(
        variant="physics_only",
        seed=args.seed,
        device=args.device,
        deterministic=args.deterministic,
        epochs=args.epochs,
        output_dir=physics_dir,
    )

    cfg_hybrid = build_p2_config(
        variant="hybrid",
        seed=args.seed,
        device=args.device,
        deterministic=args.deterministic,
        epochs=args.epochs,
        output_dir=hybrid_dir,
    )

    assert_paired_configs(
        cfg_physics,
        cfg_hybrid,
    )

    if args.check_pair_only:
        return

    output_dir = args.output_dir

    if output_dir is None:
        if args.variant == "physics_only":
            output_dir = physics_dir
        else:
            output_dir = hybrid_dir

    cfg = build_p2_config(
        variant=args.variant,
        seed=args.seed,
        device=args.device,
        deterministic=args.deterministic,
        epochs=args.epochs,
        output_dir=output_dir,
    )

    print()
    print("=" * 80)
    print("P2 FIXED-MACH ALPHA SWEEP")
    print("=" * 80)

    print(f"variant       = {args.variant}")
    print(f"seed          = {args.seed}")
    print(f"epochs        = {args.epochs}")
    print(f"device        = {args.device}")

    print(
        "anchors       = "
        + ", ".join(
            f"{x:g}"
            for x in ANCHOR_ALPHAS
        )
    )

    print(
        f"w_ci          = "
        f"{cfg.w_ci_supervision:g}"
    )

    print(
        f"w_gamma       = "
        f"{cfg.w_riccati_gamma_supervision:g}"
    )

    print(
        f"gamma every   = "
        f"{cfg.riccati_gamma_every}"
    )

    print(
        f"gamma n_xi    = "
        f"{cfg.riccati_gamma_n_xi}"
    )

    print(
        f"output        = "
        f"{output_dir}"
    )

    print("=" * 80)
    print()

    model, history = (
        train_fixed_mach_subsonic_pinn(cfg)
    )

    save_training_artifacts(
        model,
        history,
        cfg,
    )

    print()
    print(
        f"P2 {args.variant} artifacts "
        f"written to {output_dir}"
    )


if __name__ == "__main__":
    main()
