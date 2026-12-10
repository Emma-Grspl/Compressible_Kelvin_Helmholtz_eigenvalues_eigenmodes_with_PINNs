#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
PART_I = HERE.parents[2]
CODE_ROOT = PART_I / "code"

if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


from audit_p1_single_point import (  # noqa: E402
    full_domain_residual,
    load_model,
    riccati_matching_residual,
)

from src.physics.kh_subsonic_residual import (  # noqa: E402
    reconstruct_pressure_p_y_from_riccati,
)

from src.training.kh_subsonic_trainer import (  # noqa: E402
    load_shooting_classic_full_mode,
)

from src.scripts.classical.solve_mstab17_subsonic_solver import (  # noqa: E402
    Mstab17SubsonicSolver,
)


EPS = 1.0e-14


def interp_complex(
    y_src: np.ndarray,
    f_src: np.ndarray,
    y_dst: np.ndarray,
) -> np.ndarray:
    order = np.argsort(y_src)
    y = np.asarray(y_src, dtype=float)[order]
    f = np.asarray(f_src, dtype=np.complex128)[order]

    return (
        np.interp(y_dst, y, np.real(f))
        + 1j * np.interp(y_dst, y, np.imag(f))
    )


def relative_l2(
    pred: np.ndarray,
    ref: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    if mask is not None:
        pred = pred[mask]
        ref = ref[mask]

    denom = np.linalg.norm(ref)
    if denom < EPS:
        return np.nan

    return float(np.linalg.norm(pred - ref) / denom)


def real_relative_l2(
    pred: np.ndarray,
    ref: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    if mask is not None:
        pred = pred[mask]
        ref = ref[mask]

    denom = np.linalg.norm(ref)
    if denom < EPS:
        return np.nan

    return float(np.linalg.norm(pred - ref) / denom)


def rmse(
    pred: np.ndarray,
    ref: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    if mask is not None:
        pred = pred[mask]
        ref = ref[mask]

    if pred.size == 0:
        return np.nan

    return float(np.sqrt(np.mean(np.abs(pred - ref) ** 2)))


def max_abs_error(
    pred: np.ndarray,
    ref: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    if mask is not None:
        pred = pred[mask]
        ref = ref[mask]

    if pred.size == 0:
        return np.nan

    return float(np.max(np.abs(pred - ref)))


def complex_alignment(
    pred: np.ndarray,
    ref: np.ndarray,
    mask: np.ndarray,
) -> complex:
    """
    Find one complex scalar a minimizing ||a*pred-ref||_2
    on the alignment mask.
    """
    p = pred[mask]
    r = ref[mask]

    denom = np.vdot(p, p)
    if abs(denom) < EPS:
        return 1.0 + 0.0j

    return complex(np.vdot(p, r) / denom)


def overlap_error(
    pred: np.ndarray,
    ref: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    if mask is not None:
        pred = pred[mask]
        ref = ref[mask]

    npred = np.linalg.norm(pred)
    nref = np.linalg.norm(ref)

    if npred < EPS or nref < EPS:
        return np.nan

    overlap = abs(np.vdot(ref, pred)) / (nref * npred)
    overlap = float(np.clip(overlap, 0.0, 1.0))
    return 1.0 - overlap


def wrapped_phase_rmse(
    pred: np.ndarray,
    ref: np.ndarray,
    mask: np.ndarray,
) -> float:
    if not np.any(mask):
        return np.nan

    # Wrapped phase difference in [-pi, pi].
    delta = np.angle(pred[mask] * np.conj(ref[mask]))

    return float(np.sqrt(np.mean(delta**2)))


def field_metrics(
    name: str,
    pred: np.ndarray,
    ref: np.ndarray,
    core: np.ndarray,
) -> dict[str, float]:
    return {
        f"{name}_rel_l2_full": relative_l2(pred, ref),
        f"{name}_rel_l2_core": relative_l2(pred, ref, core),
        f"{name}_rmse_full": rmse(pred, ref),
        f"{name}_rmse_core": rmse(pred, ref, core),
        f"{name}_max_abs_full": max_abs_error(pred, ref),
        f"{name}_max_abs_core": max_abs_error(pred, ref, core),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Complete P1 eigenpair audit at M=alpha=0.5: "
            "spectral root, Riccati field, pressure and primitive variables."
        )
    )

    parser.add_argument("--run-dir", type=Path, required=True)

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoint_epoch_10000.pt",
    )

    parser.add_argument(
        "--n-xi",
        type=int,
        default=4001,
    )

    parser.add_argument(
        "--xi-max",
        type=float,
        default=0.95,
        help=(
            "Modal evaluation extent. 0.95 gives y≈29 for L=3, "
            "avoiding meaningless ultra-far mapped tails."
        ),
    )

    parser.add_argument(
        "--core-threshold",
        type=float,
        default=0.05,
        help=(
            "Core modal mask: |p_ref| >= threshold * max(|p_ref|)."
        ),
    )

    parser.add_argument(
        "--shooting-steps",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--pde-n-xi",
        type=int,
        default=4001,
    )

    args = parser.parse_args()

    run_dir = args.run_dir.resolve()

    config_path = run_dir / "config.csv"
    checkpoint_path = run_dir / args.checkpoint

    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    config = pd.read_csv(config_path).iloc[0]

    mach = float(config["mach"])
    alpha_value = 0.5 * (
        float(config["alpha_min"])
        + float(config["alpha_max"])
    )

    if str(config["mode_representation"]) != "riccati":
        raise RuntimeError(
            "This audit is specifically written for the Riccati P1 model."
        )

    model = load_model(
        config,
        checkpoint_path,
    )

    # ------------------------------------------------------------------
    # Spectral reference
    # ------------------------------------------------------------------

    solver = Mstab17SubsonicSolver(
        alpha=float(alpha_value),
        Mach=float(mach),
    )

    classical_result = solver.solve()

    if not classical_result.success:
        raise RuntimeError("Classical shooting reference failed.")

    ci_ref = float(classical_result.ci)

    alpha_scalar = torch.tensor(
        [[float(alpha_value)]],
        dtype=torch.float32,
    )

    with torch.no_grad():
        ci_pred = float(
            model.get_ci(alpha_scalar).item()
        )

        mapping_scale = float(
            model.get_mapping_scale().item()
        )

    ci_abs_error = abs(ci_pred - ci_ref)
    ci_rel_error = ci_abs_error / max(abs(ci_ref), EPS)

    xi_boundary = float(
        config["riccati_shooting_xi_boundary"]
    )

    F_pred = riccati_matching_residual(
        alpha=alpha_value,
        mach=mach,
        ci=ci_pred,
        mapping_scale=mapping_scale,
        xi_boundary=xi_boundary,
        n_steps=args.shooting_steps,
    )

    F_ref = riccati_matching_residual(
        alpha=alpha_value,
        mach=mach,
        ci=ci_ref,
        mapping_scale=mapping_scale,
        xi_boundary=xi_boundary,
        n_steps=args.shooting_steps,
    )

    # ------------------------------------------------------------------
    # Independent full-domain PDE residual
    # ------------------------------------------------------------------

    _, pde_stats = full_domain_residual(
        model,
        mach=mach,
        alpha_value=alpha_value,
        n_xi=args.pde_n_xi,
    )

    # ------------------------------------------------------------------
    # Classical full eigenmode from shooting
    # ------------------------------------------------------------------

    classic = load_shooting_classic_full_mode(
        float(alpha_value),
        float(mach),
    )

    y_ref_raw = np.asarray(classic["y"], dtype=float)

    order_ref = np.argsort(y_ref_raw)
    y_ref_raw = y_ref_raw[order_ref]

    p_ref_raw = np.asarray(
        classic["p"],
        dtype=np.complex128,
    )[order_ref]

    gamma_ref_raw = np.asarray(
        classic["gamma"],
        dtype=np.complex128,
    )[order_ref]

    u_ref_raw = np.asarray(
        classic["u"],
        dtype=np.complex128,
    )[order_ref]

    v_ref_raw = np.asarray(
        classic["v"],
        dtype=np.complex128,
    )[order_ref]

    rho_ref_raw = np.asarray(
        classic["rho"],
        dtype=np.complex128,
    )[order_ref]

    # ------------------------------------------------------------------
    # PINN Riccati field and reconstructed pressure
    # ------------------------------------------------------------------

    xi = torch.linspace(
        -float(args.xi_max),
        float(args.xi_max),
        int(args.n_xi),
        dtype=torch.float32,
    ).view(-1, 1)

    alpha = torch.full_like(
        xi,
        float(alpha_value),
    )

    # reconstruct_pressure_p_y_from_riccati uses the actual network
    # outputs (kappa,q), then integrates log-amplitude and phase.
    pr, pi, p_y_t, gamma_t, y_t = (
        reconstruct_pressure_p_y_from_riccati(
            model,
            xi,
            alpha,
            anchor_xi=0.0,
        )
    )

    p_pred_raw = (
        pr.detach().cpu().numpy().ravel()
        + 1j * pi.detach().cpu().numpy().ravel()
    )

    p_y_pred_raw = (
        p_y_t.detach().cpu().numpy().ravel()
    )

    gamma_pred = (
        gamma_t.detach().cpu().numpy().ravel()
    )

    y_pred = (
        y_t.detach().cpu().numpy().ravel()
    )

    # Keep only points covered by the classical reference.
    support = (
        (y_pred >= np.min(y_ref_raw))
        & (y_pred <= np.max(y_ref_raw))
    )

    y = y_pred[support]
    p_pred_raw = p_pred_raw[support]
    p_y_pred_raw = p_y_pred_raw[support]
    gamma_pred = gamma_pred[support]

    # ------------------------------------------------------------------
    # Interpolate the classical eigenpair on exactly the PINN y-grid
    # ------------------------------------------------------------------

    p_ref = interp_complex(
        y_ref_raw,
        p_ref_raw,
        y,
    )

    gamma_ref = interp_complex(
        y_ref_raw,
        gamma_ref_raw,
        y,
    )

    u_ref = interp_complex(
        y_ref_raw,
        u_ref_raw,
        y,
    )

    v_ref = interp_complex(
        y_ref_raw,
        v_ref_raw,
        y,
    )

    rho_ref = interp_complex(
        y_ref_raw,
        rho_ref_raw,
        y,
    )

    p_y_ref = gamma_ref * p_ref

    # ------------------------------------------------------------------
    # Reconstruct PINN primitive fields using the PINN eigenvalue.
    # This is essential: we audit the predicted eigenpair, not the mode
    # evaluated artificially at the classical ci.
    # ------------------------------------------------------------------

    c_pred = 1j * float(ci_pred)

    U = np.tanh(y)

    # Stable sech^2 = 1 - tanh^2.
    U_y = 1.0 - U**2

    i_alpha = 1j * float(alpha_value)

    v_pred_raw = -p_y_pred_raw / (
        i_alpha * (U - c_pred)
    )

    u_pred_raw = -(
        U_y * v_pred_raw
        + i_alpha * p_pred_raw
    ) / (
        i_alpha * (U - c_pred)
    )

    rho_pred_raw = (
        float(mach) ** 2
    ) * p_pred_raw

    # ------------------------------------------------------------------
    # One and only one complex normalization / phase alignment.
    # Determine it from pressure in the physical core and propagate it
    # to p, p_y, rho, u and v.
    # ------------------------------------------------------------------

    p_ref_abs = np.abs(p_ref)
    p_ref_peak = max(
        float(np.max(p_ref_abs)),
        EPS,
    )

    core = (
        p_ref_abs
        >= float(args.core_threshold) * p_ref_peak
    )

    if np.count_nonzero(core) < 10:
        raise RuntimeError(
            "Core mask contains too few points."
        )

    align = complex_alignment(
        p_pred_raw,
        p_ref,
        core,
    )

    p_pred = align * p_pred_raw
    p_y_pred = align * p_y_pred_raw
    rho_pred = align * rho_pred_raw
    u_pred = align * u_pred_raw
    v_pred = align * v_pred_raw

    # gamma must NOT be aligned:
    # gamma = p_y/p is invariant under complex scaling.

    kappa_pred = np.real(gamma_pred)
    q_pred = np.imag(gamma_pred)

    kappa_ref = np.real(gamma_ref)
    q_ref = np.imag(gamma_ref)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    summary: dict[str, float | int | str] = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "mach": mach,
        "alpha": alpha_value,

        "ci_pred": ci_pred,
        "ci_ref": ci_ref,
        "ci_abs_error": ci_abs_error,
        "ci_rel_error": ci_rel_error,

        "F_pred_real": F_pred.real,
        "F_pred_imag": F_pred.imag,
        "F_pred_abs": abs(F_pred),
        "F_ref_abs": abs(F_ref),

        "mapping_scale": mapping_scale,

        "n_modal_points": int(y.size),
        "n_core_points": int(np.count_nonzero(core)),
        "core_threshold": float(args.core_threshold),

        "alignment_real": align.real,
        "alignment_imag": align.imag,
        "alignment_abs": abs(align),
        "alignment_phase": np.angle(align),

        "pde_rmse_center": pde_stats["center"]["rmse"],
        "pde_rmse_intermediate": pde_stats["intermediate"]["rmse"],
        "pde_rmse_boundary_band": pde_stats["boundary_band"]["rmse"],
        "pde_rmse_full": pde_stats["full"]["rmse"],
    }

    # Primary neural object: gamma = kappa + i q.
    summary.update(
        field_metrics(
            "gamma",
            gamma_pred,
            gamma_ref,
            core,
        )
    )

    summary.update(
        {
            "kappa_rel_l2_full": real_relative_l2(
                kappa_pred,
                kappa_ref,
            ),
            "kappa_rel_l2_core": real_relative_l2(
                kappa_pred,
                kappa_ref,
                core,
            ),
            "kappa_rmse_full": rmse(
                kappa_pred,
                kappa_ref,
            ),
            "kappa_rmse_core": rmse(
                kappa_pred,
                kappa_ref,
                core,
            ),
            "kappa_max_abs_full": max_abs_error(
                kappa_pred,
                kappa_ref,
            ),
            "kappa_max_abs_core": max_abs_error(
                kappa_pred,
                kappa_ref,
                core,
            ),

            "q_rel_l2_full": real_relative_l2(
                q_pred,
                q_ref,
            ),
            "q_rel_l2_core": real_relative_l2(
                q_pred,
                q_ref,
                core,
            ),
            "q_rmse_full": rmse(
                q_pred,
                q_ref,
            ),
            "q_rmse_core": rmse(
                q_pred,
                q_ref,
                core,
            ),
            "q_max_abs_full": max_abs_error(
                q_pred,
                q_ref,
            ),
            "q_max_abs_core": max_abs_error(
                q_pred,
                q_ref,
                core,
            ),
        }
    )

    # Reconstructed fields, all with the SAME complex alignment.
    for name, pred, ref in [
        ("p", p_pred, p_ref),
        ("p_y", p_y_pred, p_y_ref),
        ("rho", rho_pred, rho_ref),
        ("u", u_pred, u_ref),
        ("v", v_pred, v_ref),
    ]:
        summary.update(
            field_metrics(
                name,
                pred,
                ref,
                core,
            )
        )

    summary["p_overlap_error_full"] = overlap_error(
        p_pred,
        p_ref,
    )

    summary["p_overlap_error_core"] = overlap_error(
        p_pred,
        p_ref,
        core,
    )

    summary["p_envelope_rel_l2_full"] = relative_l2(
        np.abs(p_pred),
        np.abs(p_ref),
    )

    summary["p_envelope_rel_l2_core"] = relative_l2(
        np.abs(p_pred),
        np.abs(p_ref),
        core,
    )

    summary["p_phase_rmse_core_rad"] = wrapped_phase_rmse(
        p_pred,
        p_ref,
        core,
    )

    summary["p_phase_rmse_core_deg"] = (
        summary["p_phase_rmse_core_rad"]
        * 180.0
        / np.pi
    )

    # ------------------------------------------------------------------
    # Detailed pointwise CSV
    # ------------------------------------------------------------------

    profile = pd.DataFrame(
        {
            "y": y,
            "core_mask": core.astype(int),

            "kappa_ref": kappa_ref,
            "kappa_pred": kappa_pred,
            "q_ref": q_ref,
            "q_pred": q_pred,

            "p_ref_real": np.real(p_ref),
            "p_ref_imag": np.imag(p_ref),
            "p_pred_real": np.real(p_pred),
            "p_pred_imag": np.imag(p_pred),

            "p_y_ref_real": np.real(p_y_ref),
            "p_y_ref_imag": np.imag(p_y_ref),
            "p_y_pred_real": np.real(p_y_pred),
            "p_y_pred_imag": np.imag(p_y_pred),

            "rho_ref_real": np.real(rho_ref),
            "rho_ref_imag": np.imag(rho_ref),
            "rho_pred_real": np.real(rho_pred),
            "rho_pred_imag": np.imag(rho_pred),

            "u_ref_real": np.real(u_ref),
            "u_ref_imag": np.imag(u_ref),
            "u_pred_real": np.real(u_pred),
            "u_pred_imag": np.imag(u_pred),

            "v_ref_real": np.real(v_ref),
            "v_ref_imag": np.imag(v_ref),
            "v_pred_real": np.real(v_pred),
            "v_pred_imag": np.imag(v_pred),

            "p_abs_ref": np.abs(p_ref),
            "p_abs_pred": np.abs(p_pred),

            "p_phase_error": np.angle(
                p_pred * np.conj(p_ref)
            ),
        }
    )

    output_dir = (
        run_dir
        / "eigenpair_audit_10k"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        output_dir
        / "eigenpair_summary.csv"
    )

    profile_path = (
        output_dir
        / "eigenpair_profile.csv"
    )

    pd.DataFrame(
        [summary]
    ).to_csv(
        summary_path,
        index=False,
    )

    profile.to_csv(
        profile_path,
        index=False,
    )

    # ------------------------------------------------------------------
    # Concise terminal report
    # ------------------------------------------------------------------

    print("=" * 88)
    print("P1 COMPLETE EIGENPAIR AUDIT")
    print("=" * 88)

    print(
        f"M={mach:.6f}  "
        f"alpha={alpha_value:.6f}"
    )

    print(
        f"ci_pred={ci_pred:.12e}  "
        f"ci_ref={ci_ref:.12e}"
    )

    print(
        f"ci_abs={ci_abs_error:.6e}  "
        f"ci_rel={ci_rel_error:.3%}"
    )

    print(
        f"|F(ci_pred)|={abs(F_pred):.6e}  "
        f"|F(ci_ref)|={abs(F_ref):.6e}"
    )

    print()
    print("PHYSICS")
    print(
        f"PDE RMSE center       = "
        f"{summary['pde_rmse_center']:.6e}"
    )
    print(
        f"PDE RMSE intermediate = "
        f"{summary['pde_rmse_intermediate']:.6e}"
    )
    print(
        f"PDE RMSE full         = "
        f"{summary['pde_rmse_full']:.6e}"
    )

    print()
    print("PRIMARY RICCATI FIELD")
    print(
        f"gamma rel L2 full/core = "
        f"{summary['gamma_rel_l2_full']:.3%} / "
        f"{summary['gamma_rel_l2_core']:.3%}"
    )
    print(
        f"kappa rel L2 full/core = "
        f"{summary['kappa_rel_l2_full']:.3%} / "
        f"{summary['kappa_rel_l2_core']:.3%}"
    )
    print(
        f"q rel L2 full/core     = "
        f"{summary['q_rel_l2_full']:.3%} / "
        f"{summary['q_rel_l2_core']:.3%}"
    )

    print()
    print("RECONSTRUCTED EIGENMODE")
    for name in ("p", "p_y", "u", "v", "rho"):
        print(
            f"{name:5s} rel L2 full/core = "
            f"{summary[f'{name}_rel_l2_full']:.3%} / "
            f"{summary[f'{name}_rel_l2_core']:.3%}"
        )

    print(
        f"p envelope rel L2 full/core = "
        f"{summary['p_envelope_rel_l2_full']:.3%} / "
        f"{summary['p_envelope_rel_l2_core']:.3%}"
    )

    print(
        f"p overlap error full/core   = "
        f"{summary['p_overlap_error_full']:.6e} / "
        f"{summary['p_overlap_error_core']:.6e}"
    )

    print(
        f"p phase RMSE core           = "
        f"{summary['p_phase_rmse_core_rad']:.6e} rad "
        f"({summary['p_phase_rmse_core_deg']:.3f} deg)"
    )

    print()
    print(f"summary : {summary_path}")
    print(f"profile : {profile_path}")


if __name__ == "__main__":
    main()
