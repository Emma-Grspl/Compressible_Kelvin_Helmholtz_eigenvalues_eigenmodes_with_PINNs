#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PART_I_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PART_I_ROOT / "code"

if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))


from src.models.kh_subsonic_pinn import (  # noqa: E402
    build_fixed_mach_model_from_config,
    load_fixed_mach_state_dict_compat,
)

from src.physics.kh_subsonic_residual import (  # noqa: E402
    pressure_ode_residual,
    riccati_boundary_band_loss_components,
    riccati_boundary_loss_components,
    riccati_center_constraints,
    riccati_shooting_match_loss,
    xi_to_y,
)

from src.scripts.classical.solve_mstab17_subsonic_solver import (  # noqa: E402
    Mstab17SubsonicSolver,
)

from src.training.kh_subsonic_trainer import (  # noqa: E402
    FullModeReferenceCache,
    PressureModeReferenceCache,
    compute_mode_diagnostics,
)


SEEDS = (1234, 2345, 3456, 4567, 5678)
VARIANTS = ("physics_only", "hybrid")

MACH = 0.5
ALPHA_MIN = 0.1
ALPHA_MAX = 0.8

ANCHOR_ALPHAS = np.asarray(
    [0.1, 0.287, 0.52, 0.8],
    dtype=float,
)

CHECKPOINT_EPOCH = 20000

# Dense spectral audit.
SPECTRAL_ALPHAS = np.linspace(
    ALPHA_MIN,
    ALPHA_MAX,
    121,
    dtype=float,
)

# Stratified independent modal / matching audit.
AUDIT_ALPHAS = np.linspace(
    ALPHA_MIN,
    ALPHA_MAX,
    11,
    dtype=float,
)

# Deterministic physics audit.
PHYSICS_ALPHAS = np.linspace(
    ALPHA_MIN,
    ALPHA_MAX,
    21,
    dtype=float,
)

PHYSICS_XI_CENTER = np.linspace(
    -0.3,
    0.3,
    129,
    dtype=float,
)

GAMMA_XI_MAX = 0.95
GAMMA_N_XI = 801
GAMMA_CORE_THRESHOLD = 0.15

SHOOTING_STEPS = 4096
SHOOTING_XI_BOUNDARY = 0.995

CLASSIC_N_POINTS = 561
CLASSIC_MAPPING_SCALE = 3.0
CLASSIC_XI_MAX = 0.99

BAND_N_POINTS = 32
BAND_XI_START = 0.94
BAND_XI_END = 0.995


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Final consolidated P2 audit at M=0.5: "
            "dense spectral accuracy, classical matching, "
            "Riccati/modal accuracy and deterministic physics."
        )
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=(
            PART_I_ROOT
            / "experiments/article_redesign/"
            "P2_fixed_mach_alpha_sweep"
        ),
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
    )

    return parser.parse_args()


def finite_float(value, *, name: str) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise RuntimeError(
            f"Non-finite {name}: {value}"
        )
    return value


def relative_l2(
    pred: np.ndarray,
    ref: np.ndarray,
) -> float:
    pred = np.asarray(pred)
    ref = np.asarray(ref)

    denom = float(np.linalg.norm(ref))

    if denom <= 1e-14:
        return float(np.linalg.norm(pred - ref))

    return float(
        np.linalg.norm(pred - ref) / denom
    )


def classical_ci(
    alpha: float,
    mach: float,
) -> float:
    solver = Mstab17SubsonicSolver(
        alpha=float(alpha),
        Mach=float(mach),
    )

    result = solver.solve()

    ci = finite_float(
        result.ci,
        name=f"classical ci(alpha={alpha})",
    )

    if ci <= 0.0:
        raise RuntimeError(
            f"Unexpected non-positive classical ci "
            f"at alpha={alpha}: {ci}"
        )

    return ci


def build_reference_ci_table(
    alphas: np.ndarray,
) -> pd.DataFrame:
    rows = []

    for i, alpha in enumerate(alphas):
        ci = classical_ci(
            float(alpha),
            MACH,
        )

        rows.append(
            {
                "alpha": float(alpha),
                "ci_ref": ci,
            }
        )

        if (
            i == 0
            or (i + 1) % 20 == 0
            or i + 1 == len(alphas)
        ):
            print(
                f"  classical ci reference "
                f"{i + 1:3d}/{len(alphas)}",
                flush=True,
            )

    return pd.DataFrame(rows)


def load_terminal_model(
    run_dir: Path,
    device: torch.device,
):
    config_path = run_dir / "config.csv"
    checkpoint_path = (
        run_dir
        / "model_best.pt"
    )

    if not config_path.exists():
        raise FileNotFoundError(config_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    config = pd.read_csv(config_path).iloc[0]

    model = build_fixed_mach_model_from_config(
        config
    ).to(device)

    state = torch.load(
        checkpoint_path,
        map_location=device,
    )

    if (
        isinstance(state, dict)
        and "model_state_dict" in state
    ):
        state = state["model_state_dict"]

    load_fixed_mach_state_dict_compat(
        model,
        state,
    )

    model.mach = MACH
    model.eval()

    return model, config, checkpoint_path


def verify_final_config(
    config: pd.Series,
    *,
    variant: str,
    seed: int,
) -> None:
    expected_ci = (
        0.0
        if variant == "physics_only"
        else 5.0
    )

    expected_gamma = (
        0.0
        if variant == "physics_only"
        else 1.0
    )

    checks = {
        "mach": MACH,
        "alpha_min": ALPHA_MIN,
        "alpha_max": ALPHA_MAX,
        "epochs": CHECKPOINT_EPOCH,
        "seed": seed,
        "w_ci_supervision": expected_ci,
        "w_riccati_gamma_supervision":
            expected_gamma,
        "w_ci_low_alpha_zero": 0.0,
        "w_ci_smoothness": 0.0,
    }

    for key, expected in checks.items():
        if key not in config.index:
            raise RuntimeError(
                f"Missing config key {key!r}"
            )

        actual = float(config[key])

        if not np.isclose(
            actual,
            float(expected),
            rtol=0.0,
            atol=1e-12,
        ):
            raise RuntimeError(
                f"Config mismatch for "
                f"{variant}/seed_{seed}: "
                f"{key}={actual}, expected={expected}"
            )


def predict_ci(
    model,
    alphas: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    alpha_t = torch.tensor(
        alphas,
        dtype=torch.float32,
        device=device,
    ).view(-1, 1)

    with torch.no_grad():
        ci = (
            model.get_ci(alpha_t)
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )

    return ci.astype(float)


def deterministic_physics_audit(
    model,
    device: torch.device,
) -> dict[str, float]:
    # ----------------------------------------------------------
    # PDE residual on a fixed tensor-product grid in the exact
    # retained training interior xi in [-0.3, 0.3].
    # ----------------------------------------------------------

    aa, xx = np.meshgrid(
        PHYSICS_ALPHAS,
        PHYSICS_XI_CENTER,
        indexing="ij",
    )

    alpha = torch.tensor(
        aa.reshape(-1, 1),
        dtype=torch.float32,
        device=device,
    )

    xi = torch.tensor(
        xx.reshape(-1, 1),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )

    res_r, res_i, _ = pressure_ode_residual(
        model,
        xi,
        alpha,
        MACH,
    )

    pde_mse = torch.mean(
        res_r.pow(2)
        + res_i.pow(2)
    )

    pde_rmse = torch.sqrt(pde_mse)

    # ----------------------------------------------------------
    # Deterministic far-field BC grid.
    # ----------------------------------------------------------

    alpha_bc = torch.tensor(
        PHYSICS_ALPHAS,
        dtype=torch.float32,
        device=device,
    ).view(-1, 1)

    xi_left = torch.full_like(
        alpha_bc,
        -SHOOTING_XI_BOUNDARY,
    )

    xi_right = torch.full_like(
        alpha_bc,
        SHOOTING_XI_BOUNDARY,
    )

    bc_kappa, bc_q = (
        riccati_boundary_loss_components(
            model,
            xi_left,
            xi_right,
            alpha_bc,
        )
    )

    # ----------------------------------------------------------
    # Center constraints.
    # ----------------------------------------------------------

    center_kappa, center_peak = (
        riccati_center_constraints(
            model,
            alpha_bc,
            center_xi=0.0,
        )
    )

    # ----------------------------------------------------------
    # Boundary band.
    #
    # Evaluate each alpha separately so every alpha sees the
    # same 32-point deterministic spatial band.
    # ----------------------------------------------------------

    band_kappa_values = []
    band_q_values = []

    for alpha_value in PHYSICS_ALPHAS:
        alpha_one = torch.tensor(
            [[float(alpha_value)]],
            dtype=torch.float32,
            device=device,
        )

        band_k, band_q = (
            riccati_boundary_band_loss_components(
                model,
                alpha_one,
                n_points=BAND_N_POINTS,
                xi_start=BAND_XI_START,
                xi_end=BAND_XI_END,
            )
        )

        band_kappa_values.append(band_k)
        band_q_values.append(band_q)

    band_kappa = torch.stack(
        band_kappa_values
    ).mean()

    band_q = torch.stack(
        band_q_values
    ).mean()

    # Exact common P2 physics objective.
    # No spectral priors remain in final P2.
    physics_total = (
        pde_mse
        + 10.0 * bc_kappa
        + 20.0 * bc_q
        + 5.0 * center_kappa
        + 2.0 * center_peak
        + 2.0 * band_kappa
        + 8.0 * band_q
    )

    return {
        "physics_total":
            float(physics_total.detach().cpu()),
        "pde_mse":
            float(pde_mse.detach().cpu()),
        "pde_rmse":
            float(pde_rmse.detach().cpu()),
        "bc_kappa":
            float(bc_kappa.detach().cpu()),
        "bc_q":
            float(bc_q.detach().cpu()),
        "center_kappa":
            float(center_kappa.detach().cpu()),
        "center_peak":
            float(center_peak.detach().cpu()),
        "band_kappa":
            float(band_kappa.detach().cpu()),
        "band_q":
            float(band_q.detach().cpu()),
    }


def matching_audit(
    model,
    alphas: np.ndarray,
    device: torch.device,
) -> list[dict]:
    rows = []

    for alpha_value in alphas:
        alpha = torch.tensor(
            [[float(alpha_value)]],
            dtype=torch.float32,
            device=device,
        )

        with torch.no_grad():
            loss = riccati_shooting_match_loss(
                model,
                alpha,
                MACH,
                n_steps=SHOOTING_STEPS,
                xi_boundary=SHOOTING_XI_BOUNDARY,
            )

        mismatch = float(
            np.sqrt(
                max(
                    float(loss.detach().cpu()),
                    0.0,
                )
            )
        )

        rows.append(
            {
                "alpha": float(alpha_value),
                "matching_abs_F": mismatch,
            }
        )

    return rows


def gamma_audit(
    model,
    alphas: np.ndarray,
    device: torch.device,
    full_reference_cache: FullModeReferenceCache,
) -> list[dict]:
    rows = []

    xi = torch.linspace(
        -GAMMA_XI_MAX,
        GAMMA_XI_MAX,
        GAMMA_N_XI,
        dtype=torch.float32,
        device=device,
    ).view(-1, 1)

    for alpha_value in alphas:
        alpha = torch.full_like(
            xi,
            float(alpha_value),
        )

        with torch.no_grad():
            pred = model(
                xi,
                alpha,
            )

            gamma_pred = (
                pred[:, 0]
                + 1j * pred[:, 1]
            ).detach().cpu().numpy()

            y_pred = (
                xi_to_y(
                    xi,
                    model.get_mapping_scale(),
                )
                .detach()
                .cpu()
                .numpy()
                .reshape(-1)
            )

        fields_ref = full_reference_cache.get(
            float(alpha_value)
        )

        y_ref = np.asarray(
            fields_ref["y"],
            dtype=float,
        )

        gamma_ref = np.asarray(
            fields_ref["gamma"],
            dtype=np.complex128,
        )

        p_ref = np.asarray(
            fields_ref["p"],
            dtype=np.complex128,
        )

        overlap = (
            (y_pred >= float(np.min(y_ref)))
            & (y_pred <= float(np.max(y_ref)))
        )

        if not np.any(overlap):
            raise RuntimeError(
                "No gamma overlap at "
                f"alpha={alpha_value}"
            )

        y = y_pred[overlap]
        gamma_p = gamma_pred[overlap]

        gamma_r = (
            np.interp(
                y,
                y_ref,
                np.real(gamma_ref),
            )
            + 1j
            * np.interp(
                y,
                y_ref,
                np.imag(gamma_ref),
            )
        )

        p_r = (
            np.interp(
                y,
                y_ref,
                np.real(p_ref),
            )
            + 1j
            * np.interp(
                y,
                y_ref,
                np.imag(p_ref),
            )
        )

        amp_threshold = (
            GAMMA_CORE_THRESHOLD
            * max(
                float(np.max(np.abs(p_ref))),
                1e-12,
            )
        )

        core = (
            np.abs(p_r)
            >= amp_threshold
        )

        if not np.any(core):
            raise RuntimeError(
                "Empty gamma core mask at "
                f"alpha={alpha_value}"
            )

        rows.append(
            {
                "alpha": float(alpha_value),

                "gamma_rel_l2_full":
                    relative_l2(
                        gamma_p,
                        gamma_r,
                    ),

                "gamma_rel_l2_core":
                    relative_l2(
                        gamma_p[core],
                        gamma_r[core],
                    ),

                "kappa_rel_l2_core":
                    relative_l2(
                        np.real(gamma_p[core]),
                        np.real(gamma_r[core]),
                    ),

                "q_rel_l2_core":
                    relative_l2(
                        np.imag(gamma_p[core]),
                        np.imag(gamma_r[core]),
                    ),

                "n_gamma_full":
                    int(np.count_nonzero(overlap)),

                "n_gamma_core":
                    int(np.count_nonzero(core)),
            }
        )

    return rows


def summarize_run(
    *,
    variant: str,
    seed: int,
    spectral: pd.DataFrame,
    anchor: pd.DataFrame,
    matching: pd.DataFrame,
    modal: pd.DataFrame,
    gamma: pd.DataFrame,
    physics: dict[str, float],
) -> dict:
    abs_err = spectral["ci_abs_error"].to_numpy()
    rel_err = spectral["ci_rel_error"].to_numpy()

    match = matching[
        "matching_abs_F"
    ].to_numpy()

    return {
        "variant": variant,
        "seed": int(seed),

        "ci_mae":
            float(np.mean(abs_err)),
        "ci_median_abs":
            float(np.median(abs_err)),
        "ci_p95_abs":
            float(np.quantile(abs_err, 0.95)),
        "ci_max_abs":
            float(np.max(abs_err)),
        "ci_mean_rel":
            float(np.mean(rel_err)),
        "ci_max_rel":
            float(np.max(rel_err)),

        "anchor_ci_mae":
            float(
                anchor["ci_abs_error"].mean()
            ),
        "anchor_ci_max_abs":
            float(
                anchor["ci_abs_error"].max()
            ),

        "match_median_abs_F":
            float(np.median(match)),
        "match_p95_abs_F":
            float(np.quantile(match, 0.95)),
        "match_max_abs_F":
            float(np.max(match)),
        "match_fraction_lt_1e2":
            float(np.mean(match < 1e-2)),
        "match_fraction_lt_1e3":
            float(np.mean(match < 1e-3)),

        "p_rel_mean":
            float(modal["p_rel"].mean()),
        "p_rel_max":
            float(modal["p_rel"].max()),

        "env_rel_mean":
            float(modal["env_rel"].mean()),
        "phase_rel_mean":
            float(modal["phase_rel"].mean()),

        "gamma_rel_core_mean":
            float(
                gamma[
                    "gamma_rel_l2_core"
                ].mean()
            ),
        "gamma_rel_core_max":
            float(
                gamma[
                    "gamma_rel_l2_core"
                ].max()
            ),

        "kappa_rel_core_mean":
            float(
                gamma[
                    "kappa_rel_l2_core"
                ].mean()
            ),
        "q_rel_core_mean":
            float(
                gamma[
                    "q_rel_l2_core"
                ].mean()
            ),

        **physics,
    }


def main() -> None:
    args = parse_args()

    root = args.root.resolve()
    analysis_dir = Path(__import__("os").environ["KH_P2_BEST_ANALYSIS_DIR"]).resolve()
    analysis_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(args.device)

    print("=" * 88)
    print("P2 FINAL CONSOLIDATED AUDIT")
    print("=" * 88)
    print(f"root              = {root}")
    print(f"checkpoint epoch  = {CHECKPOINT_EPOCH}")
    print(f"device            = {device}")
    print(f"dense ci points   = {len(SPECTRAL_ALPHAS)}")
    print(f"modal/match pts   = {len(AUDIT_ALPHAS)}")
    print(f"physics alphas    = {len(PHYSICS_ALPHAS)}")
    print()

    # ----------------------------------------------------------
    # Build classical spectral references ONCE.
    # ----------------------------------------------------------

    all_reference_alphas = np.unique(
        np.concatenate(
            [
                SPECTRAL_ALPHAS,
                ANCHOR_ALPHAS,
            ]
        )
    )

    print("Building classical ci reference...")
    reference_df = build_reference_ci_table(
        all_reference_alphas
    )

    reference_df.to_csv(
        analysis_dir
        / "P2_FINAL_classical_ci_reference.csv",
        index=False,
    )

    ci_ref_map = {
        round(float(row.alpha), 12):
            float(row.ci_ref)
        for row in reference_df.itertuples()
    }

    # Modal reference caches are shared across all ten runs.
    pressure_reference_cache = (
        PressureModeReferenceCache(
            mach=MACH,
            n_points=CLASSIC_N_POINTS,
            mapping_scale=CLASSIC_MAPPING_SCALE,
            xi_max=CLASSIC_XI_MAX,
        )
    )

    full_reference_cache = (
        FullModeReferenceCache(
            mach=MACH,
            n_points=CLASSIC_N_POINTS,
            mapping_scale=CLASSIC_MAPPING_SCALE,
            xi_max=CLASSIC_XI_MAX,
        )
    )

    spectral_rows = []
    anchor_rows = []
    matching_rows = []
    modal_rows = []
    gamma_rows = []
    physics_rows = []
    summary_rows = []

    # ----------------------------------------------------------
    # Ten terminal 20k checkpoints.
    # ----------------------------------------------------------

    for seed in SEEDS:
        for variant in VARIANTS:
            run_dir = (
                root
                / "runs"
                / variant
                / f"seed_{seed}"
            )

            print()
            print("-" * 88)
            print(
                f"{variant:12s} | "
                f"seed={seed}"
            )
            print("-" * 88)

            model, config, checkpoint_path = (
                load_terminal_model(
                    run_dir,
                    device,
                )
            )

            verify_final_config(
                config,
                variant=variant,
                seed=seed,
            )

            print(
                "checkpoint:",
                checkpoint_path,
            )

            # --------------------------------------------------
            # Dense spectral audit: 121 points.
            # --------------------------------------------------

            ci_pred = predict_ci(
                model,
                SPECTRAL_ALPHAS,
                device,
            )

            local_spectral_rows = []

            for alpha, pred in zip(
                SPECTRAL_ALPHAS,
                ci_pred,
            ):
                ref = ci_ref_map[
                    round(float(alpha), 12)
                ]

                abs_err = abs(
                    float(pred) - ref
                )

                rel_err = (
                    abs_err
                    / max(abs(ref), 1e-12)
                )

                row = {
                    "variant": variant,
                    "seed": seed,
                    "alpha": float(alpha),
                    "ci_ref": ref,
                    "ci_pred": float(pred),
                    "ci_abs_error": abs_err,
                    "ci_rel_error": rel_err,
                }

                local_spectral_rows.append(row)
                spectral_rows.append(row)

            spectral_df = pd.DataFrame(
                local_spectral_rows
            )

            # --------------------------------------------------
            # Exact four spectral anchors.
            # --------------------------------------------------

            anchor_pred = predict_ci(
                model,
                ANCHOR_ALPHAS,
                device,
            )

            local_anchor_rows = []

            for alpha, pred in zip(
                ANCHOR_ALPHAS,
                anchor_pred,
            ):
                ref = ci_ref_map[
                    round(float(alpha), 12)
                ]

                abs_err = abs(
                    float(pred) - ref
                )

                row = {
                    "variant": variant,
                    "seed": seed,
                    "alpha": float(alpha),
                    "ci_ref": ref,
                    "ci_pred": float(pred),
                    "ci_abs_error": abs_err,
                    "ci_rel_error":
                        abs_err
                        / max(abs(ref), 1e-12),
                }

                local_anchor_rows.append(row)
                anchor_rows.append(row)

            anchor_df = pd.DataFrame(
                local_anchor_rows
            )

            # --------------------------------------------------
            # Classical Riccati matching.
            # --------------------------------------------------

            local_matching = pd.DataFrame(
                matching_audit(
                    model,
                    AUDIT_ALPHAS,
                    device,
                )
            )

            local_matching.insert(
                0,
                "seed",
                seed,
            )

            local_matching.insert(
                0,
                "variant",
                variant,
            )

            matching_rows.extend(
                local_matching.to_dict(
                    orient="records"
                )
            )

            # --------------------------------------------------
            # Existing canonical pressure-mode diagnostics.
            # --------------------------------------------------

            local_modal_rows = []

            for alpha in AUDIT_ALPHAS:
                diag = compute_mode_diagnostics(
                    model,
                    alpha=float(alpha),
                    device=device,
                    n_y=801,
                    reference_cache=
                        pressure_reference_cache,
                    phase_mask_fraction=0.15,
                )

                if not isinstance(diag, dict):
                    raise RuntimeError(
                        "Mode diagnostics failed "
                        f"for alpha={alpha}"
                    )

                row = {
                    "variant": variant,
                    "seed": seed,
                    "alpha": float(alpha),
                    **diag,
                }

                local_modal_rows.append(row)
                modal_rows.append(row)

            modal_df = pd.DataFrame(
                local_modal_rows
            )

            # --------------------------------------------------
            # Direct gamma audit.
            # --------------------------------------------------

            local_gamma = pd.DataFrame(
                gamma_audit(
                    model,
                    AUDIT_ALPHAS,
                    device,
                    full_reference_cache,
                )
            )

            local_gamma.insert(
                0,
                "seed",
                seed,
            )

            local_gamma.insert(
                0,
                "variant",
                variant,
            )

            gamma_rows.extend(
                local_gamma.to_dict(
                    orient="records"
                )
            )

            # --------------------------------------------------
            # Fully deterministic common-physics audit.
            # --------------------------------------------------

            physics = (
                deterministic_physics_audit(
                    model,
                    device,
                )
            )

            physics_row = {
                "variant": variant,
                "seed": seed,
                **physics,
            }

            physics_rows.append(
                physics_row
            )

            # --------------------------------------------------
            # Run summary.
            # --------------------------------------------------

            run_summary = summarize_run(
                variant=variant,
                seed=seed,
                spectral=spectral_df,
                anchor=anchor_df,
                matching=local_matching,
                modal=modal_df,
                gamma=local_gamma,
                physics=physics,
            )

            summary_rows.append(
                run_summary
            )

            print(
                f"ci MAE       = "
                f"{run_summary['ci_mae']:.6e}"
            )
            print(
                f"ci max       = "
                f"{run_summary['ci_max_abs']:.6e}"
            )
            print(
                f"anchor MAE   = "
                f"{run_summary['anchor_ci_mae']:.6e}"
            )
            print(
                f"median |F|   = "
                f"{run_summary['match_median_abs_F']:.6e}"
            )
            print(
                f"p_rel mean   = "
                f"{100.0 * run_summary['p_rel_mean']:.3f}%"
            )
            print(
                f"gamma core   = "
                f"{100.0 * run_summary['gamma_rel_core_mean']:.3f}%"
            )
            print(
                f"physics loss = "
                f"{run_summary['physics_total']:.6e}"
            )

    # ----------------------------------------------------------
    # Write pointwise products.
    # ----------------------------------------------------------

    spectral_df_all = pd.DataFrame(
        spectral_rows
    )

    anchor_df_all = pd.DataFrame(
        anchor_rows
    )

    matching_df_all = pd.DataFrame(
        matching_rows
    )

    modal_df_all = pd.DataFrame(
        modal_rows
    )

    gamma_df_all = pd.DataFrame(
        gamma_rows
    )

    physics_df_all = pd.DataFrame(
        physics_rows
    )

    summary_df = pd.DataFrame(
        summary_rows
    )

    spectral_df_all.to_csv(
        analysis_dir
        / "P2_FINAL_spectral_points.csv",
        index=False,
    )

    anchor_df_all.to_csv(
        analysis_dir
        / "P2_FINAL_anchor_points.csv",
        index=False,
    )

    matching_df_all.to_csv(
        analysis_dir
        / "P2_FINAL_matching_points.csv",
        index=False,
    )

    modal_df_all.to_csv(
        analysis_dir
        / "P2_FINAL_modal_points.csv",
        index=False,
    )

    gamma_df_all.to_csv(
        analysis_dir
        / "P2_FINAL_gamma_points.csv",
        index=False,
    )

    physics_df_all.to_csv(
        analysis_dir
        / "P2_FINAL_physics_audit.csv",
        index=False,
    )

    summary_df.to_csv(
        analysis_dir
        / "P2_FINAL_run_summary.csv",
        index=False,
    )

    # ----------------------------------------------------------
    # Paired seed-level comparison.
    # ----------------------------------------------------------

    paired_rows = []

    for seed in SEEDS:
        physics = summary_df[
            (summary_df["variant"] == "physics_only")
            & (summary_df["seed"] == seed)
        ].iloc[0]

        hybrid = summary_df[
            (summary_df["variant"] == "hybrid")
            & (summary_df["seed"] == seed)
        ].iloc[0]

        paired_rows.append(
            {
                "seed": seed,

                "ci_mae_physics":
                    physics["ci_mae"],
                "ci_mae_hybrid":
                    hybrid["ci_mae"],
                "ci_mae_reduction_pct":
                    100.0
                    * (
                        1.0
                        - hybrid["ci_mae"]
                        / physics["ci_mae"]
                    ),

                "p_rel_mean_physics":
                    physics["p_rel_mean"],
                "p_rel_mean_hybrid":
                    hybrid["p_rel_mean"],
                "p_rel_reduction_pct":
                    100.0
                    * (
                        1.0
                        - hybrid["p_rel_mean"]
                        / physics["p_rel_mean"]
                    ),

                "gamma_core_physics":
                    physics[
                        "gamma_rel_core_mean"
                    ],
                "gamma_core_hybrid":
                    hybrid[
                        "gamma_rel_core_mean"
                    ],

                "match_median_physics":
                    physics[
                        "match_median_abs_F"
                    ],
                "match_median_hybrid":
                    hybrid[
                        "match_median_abs_F"
                    ],

                "physics_total_physics":
                    physics[
                        "physics_total"
                    ],
                "physics_total_hybrid":
                    hybrid[
                        "physics_total"
                    ],
            }
        )

    paired_df = pd.DataFrame(
        paired_rows
    )

    paired_df.to_csv(
        analysis_dir
        / "P2_FINAL_paired_summary.csv",
        index=False,
    )

    # ----------------------------------------------------------
    # Aggregate variant summary.
    # ----------------------------------------------------------

    aggregate_rows = []

    aggregate_columns = [
        "ci_mae",
        "ci_median_abs",
        "ci_p95_abs",
        "ci_max_abs",
        "anchor_ci_mae",
        "match_median_abs_F",
        "match_max_abs_F",
        "match_fraction_lt_1e2",
        "p_rel_mean",
        "p_rel_max",
        "gamma_rel_core_mean",
        "gamma_rel_core_max",
        "physics_total",
        "pde_rmse",
    ]

    for variant in VARIANTS:
        sub = summary_df[
            summary_df["variant"]
            == variant
        ]

        row = {
            "variant": variant,
            "n_seeds": len(sub),
        }

        for column in aggregate_columns:
            row[f"{column}_mean"] = float(
                sub[column].mean()
            )

            row[f"{column}_std"] = float(
                sub[column].std(
                    ddof=1
                )
            )

        aggregate_rows.append(row)

    aggregate_df = pd.DataFrame(
        aggregate_rows
    )

    aggregate_df.to_csv(
        analysis_dir
        / "P2_FINAL_variant_summary.csv",
        index=False,
    )

    metadata = {
        "mach": MACH,
        "alpha_min": ALPHA_MIN,
        "alpha_max": ALPHA_MAX,
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "checkpoint_epoch": CHECKPOINT_EPOCH,
        "checkpoint_policy":
            "terminal fixed-budget checkpoint only",
        "spectral_points":
            len(SPECTRAL_ALPHAS),
        "audit_alphas":
            AUDIT_ALPHAS.tolist(),
        "anchor_alphas":
            ANCHOR_ALPHAS.tolist(),
        "physics_alphas":
            len(PHYSICS_ALPHAS),
        "physics_xi_center":
            [
                float(PHYSICS_XI_CENTER[0]),
                float(PHYSICS_XI_CENTER[-1]),
            ],
        "gamma_xi_max":
            GAMMA_XI_MAX,
        "gamma_n_xi":
            GAMMA_N_XI,
        "gamma_core_threshold":
            GAMMA_CORE_THRESHOLD,
        "shooting_steps":
            SHOOTING_STEPS,
        "shooting_xi_boundary":
            SHOOTING_XI_BOUNDARY,
        "final_spectral_priors": {
            "w_ci_low_alpha_zero": 0.0,
            "w_ci_smoothness": 0.0,
        },
        "supervision": {
            "physics_only": {
                "w_ci": 0.0,
                "w_gamma": 0.0,
            },
            "hybrid": {
                "w_ci": 5.0,
                "w_gamma": 1.0,
            },
        },
    }

    (
        analysis_dir
        / "P2_FINAL_AUDIT_METADATA.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        )
        + "\n"
    )

    # ----------------------------------------------------------
    # Console report.
    # ----------------------------------------------------------

    print()
    print("=" * 88)
    print("FINAL RUN SUMMARY")
    print("=" * 88)

    display_columns = [
        "variant",
        "seed",
        "ci_mae",
        "ci_max_abs",
        "anchor_ci_mae",
        "match_median_abs_F",
        "p_rel_mean",
        "gamma_rel_core_mean",
        "physics_total",
    ]

    print(
        summary_df[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6e}",
        )
    )

    print()
    print("=" * 88)
    print("VARIANT AGGREGATES")
    print("=" * 88)

    aggregate_display = [
        "variant",
        "ci_mae_mean",
        "ci_mae_std",
        "p_rel_mean_mean",
        "gamma_rel_core_mean_mean",
        "match_median_abs_F_mean",
        "physics_total_mean",
    ]

    print(
        aggregate_df[
            aggregate_display
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6e}",
        )
    )

    print()
    print("=" * 88)
    print("PAIRED IMPROVEMENTS")
    print("=" * 88)

    print(
        paired_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6e}",
        )
    )

    print()
    print("=" * 88)
    print("WRITTEN")
    print("=" * 88)

    for path in sorted(
        analysis_dir.glob(
            "P2_FINAL_*"
        )
    ):
        print(path)


if __name__ == "__main__":
    main()
