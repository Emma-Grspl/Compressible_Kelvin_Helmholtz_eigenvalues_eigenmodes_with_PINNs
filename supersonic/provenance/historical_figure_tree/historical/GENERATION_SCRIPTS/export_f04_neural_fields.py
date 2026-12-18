#!/usr/bin/env python3
"""Inference-only F04 exporter for the three frozen REFERENCE targets.

This adapter deliberately does not import any trainer, optimizer, shooting
solver, or benchmark driver.  It instantiates the archived model classes,
loads the three SHA-pinned checkpoints read-only, evaluates only target IDs
667, 48, and 6, and reproduces the frozen S8 scoring geometry.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "09_ARTICLE_ASSETS" / "FIGURES" / "F04" / "data"
POINTWISE = ROOT / "04_RESULTS" / "REFERENCE" / "POINTWISE_FIX1_2000.csv"
ROUTING = ROOT / "03_REFERENCES" / "FIXED_ROUTING_2000.csv"
REGISTRY = ROOT / "06_MANIFESTS" / "MODEL_REGISTRY.csv"
REF_ROOT = (
    ROOT
    / "08_RUNTIME/WORK/KH_SUP_REF2000_V1/references/"
      "CLASSICAL_REF2000_REBUILD_FIX1_20261205"
)
ARCH = (
    ROOT
    / "02_PIPELINES/SHARED_DEPENDENCIES/objects/"
      "3ebb0362c92853c0d7bafcb3bab7a7b2c00c4a471d45765a0d289e1f675556f7/"
      "kh_supersonic_global_kappa_q_logamp.py"
)
DIRECT_ARCH = (
    ROOT
    / "02_PIPELINES/SHARED_DEPENDENCIES/objects/"
      "f98d134c0f81494ddd7ecef06f13cc2047221dbe9157183d60373943f9ad0049/"
      "kh_direct_model_v1.py"
)
MAPPING = (
    ROOT
    / "02_PIPELINES/SHARED_DEPENDENCIES/objects/"
      "0f4c059143191083f13b7cadf4279c609ed8d0a3ddd4d032f7eaf4a2bd8ed2e5/"
      "kh_supersonic_riccati_residual.py"
)
SCORER_RICCATI = (
    ROOT
    / "02_PIPELINES/SHARED_DEPENDENCIES/objects/"
      "9307c878db0c3b228f8f173036d6fc127be0787cd8a651b5a38505ac57b2344d/"
      "kh_sup_n120_composite_modal_s8_v1.py"
)
SCORER_DIRECT = (
    ROOT
    / "02_PIPELINES/SHARED_DEPENDENCIES/objects/"
      "e5bafa538ec495cd469977ef345e1ee4f159c6bcdfd56dd5591281d188a4f576/"
      "kh_direct_s8_v1.py"
)

NGRID = 241
GRID = np.linspace(-12.0, 12.0, NGRID)
TARGETS = {
    667: {
        "role": "typical",
        "parent": "PINN_09",
        "candidate": "D_PINN_09",
        "Mach": 1.325,
        "alpha": 0.244446279,
        "representation": "Riccati (kappa, q, centered log-amplitude)",
        "checkpoint_sha256": "6ffb47513d4e84c3169d36ebbe921b4aca9f4f9a4997b6e54717c7420881d940",
        "mode_sha256": "356f9632231a17d60c9b10f338014d31e96490f26a1565222b4d97894f2807ca",
        "reason": "nearest median p_rel_l2 among REFERENCE joint successes excluding PINN_02",
    },
    48: {
        "role": "difficult",
        "parent": "PINN_01",
        "candidate": "P01_WIDTH_X1P5",
        "Mach": 1.025,
        "alpha": 0.05,
        "representation": "Riccati (kappa, q, centered log-amplitude)",
        "checkpoint_sha256": "2b49eebeb87b17a85acd76d1bb929fa20457c884f9dd51164ef25d99761de88e",
        "mode_sha256": "daae73e4192018d13e40a4093df8b5ab257967cddcf1f03172bf77b98543b39a",
        "reason": "minimum dp_overlap among REFERENCE modal failures with S5 pass",
    },
    6: {
        "role": "direct representation",
        "parent": "PINN_02",
        "candidate": "P02_DIRECT_P_SCALED",
        "Mach": 1.0,
        "alpha": 0.062299268,
        "representation": "direct p_scaled (Re p, Im p, Re p_y, Im p_y)",
        "checkpoint_sha256": "05553d45142741513e4729c474f7c0bb1433a606fcb9a7039baffa760253b3f0",
        "mode_sha256": "296ab4e114e2e2b71fc490b7aeb0bf4d17a5bbc7fcec563c9f917afb07e058cd",
        "reason": "nearest median p_rel_l2 among PINN_02 joint successes",
    },
}
ORDER = [667, 48, 6]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError("STOP: " + message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def import_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_architectures():
    global_module = import_file(ARCH, "f04_kh_global_arch")
    src = sys.modules.setdefault("src", types.ModuleType("src"))
    models = sys.modules.setdefault("src.models", types.ModuleType("src.models"))
    setattr(src, "models", models)
    sys.modules["src.models.kh_supersonic_global_kappa_q_logamp"] = global_module
    setattr(models, "kh_supersonic_global_kappa_q_logamp", global_module)
    direct_module = import_file(DIRECT_ARCH, "f04_kh_direct_arch")
    return global_module, direct_module


def model_kwargs(config: dict) -> dict:
    m = config["model"]
    return {
        "alpha_min": float(config["alpha_min"]),
        "alpha_max": float(config["alpha_max"]),
        "mach_min": float(config["mach_min"]),
        "mach_max": float(config["mach_max"]),
        "xi_max": float(m["xi_max"]),
        "mapping_scale": float(m["mapping_scale"]),
        "spectral_width": int(m["spectral_width"]),
        "spectral_depth": int(m["spectral_depth"]),
        "modal_width": int(m["modal_width"]),
        "modal_depth": int(m["modal_depth"]),
        "n_frequencies": int(m["n_frequencies"]),
        "mode_experts": int(m["mode_experts"]),
        "cr_min": float(m["cr_min"]),
        "cr_max": float(m["cr_max"]),
        "ci_floor": float(m["ci_floor"]),
        "ci_max": float(m["ci_max"]),
    }


def build_model(target: dict, global_module, direct_module):
    checkpoint_path = ROOT / "01_CHECKPOINTS/REFERENCE" / target["parent"] / "selected_checkpoint.pt"
    require(checkpoint_path.is_file(), f"missing checkpoint {checkpoint_path}")
    require(sha256(checkpoint_path) == target["checkpoint_sha256"], f"checkpoint SHA drift {target['parent']}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    require(checkpoint.get("stage") == "joint", f"checkpoint is not joint stage {target['parent']}")
    config = checkpoint["config"]
    if target["parent"] == "PINN_02":
        require(config.get("modal_representation") == "p_scaled", "PINN_02 modal representation drift")
        model = direct_module.KHSupersonicDirectPINN(
            variant=config["modal_representation"], **model_kwargs(config)
        )
    else:
        model = global_module.KHSupersonicGlobalPINN(**model_kwargs(config))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.cpu().eval(), checkpoint_path, config


def y_to_xi(y: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    scale = torch.as_tensor(scale, dtype=y.dtype, device=y.device)
    return 2.0 * y / (scale + torch.sqrt(scale.square() + 4.0 * y.square()))


def overlap(x: np.ndarray, z: np.ndarray) -> float:
    denominator = np.linalg.norm(x) * np.linalg.norm(z)
    return float(abs(np.vdot(x, z)) / denominator) if denominator > 0 else math.nan


def infer_one(target_id: int, target: dict, global_module, direct_module, archived: dict):
    model, checkpoint_path, checkpoint_config = build_model(target, global_module, direct_module)
    mode_path = REF_ROOT / f"points/ID{target_id:04d}/mode_strict.npz"
    require(mode_path.is_file(), f"missing reference mode {mode_path}")
    require(sha256(mode_path) == target["mode_sha256"], f"mode SHA drift {target_id}")

    with np.load(mode_path, allow_pickle=False) as archive:
        require({"y", "kappa", "q", "p_real", "p_imag"}.issubset(archive.files), f"mode fields missing {target_id}")
        y_full = np.asarray(archive["y"], dtype=float)
        p_full = np.asarray(archive["p_real"], dtype=float) + 1j * np.asarray(archive["p_imag"], dtype=float)
        kappa_full = np.asarray(archive["kappa"], dtype=float)
        q_full = np.asarray(archive["q"], dtype=float)
    require(np.all(np.diff(y_full) > 0), f"reference y not increasing {target_id}")
    require(y_full.min() <= -12.0 and y_full.max() >= 12.0, f"reference window incomplete {target_id}")

    p_ref = np.interp(GRID, y_full, p_full.real) + 1j * np.interp(GRID, y_full, p_full.imag)
    kappa_ref = np.interp(GRID, y_full, kappa_full)
    q_ref = np.interp(GRID, y_full, q_full)
    pprime_ref = p_ref * (kappa_ref + 1j * q_ref)
    mask = np.abs(p_ref) >= 0.02 * np.max(np.abs(p_full))
    require(int(mask.sum()) >= 32, f"S8 mask too short {target_id}")

    dtype = next(model.parameters()).dtype
    y_tensor = torch.as_tensor(GRID, dtype=dtype).reshape(-1, 1)
    xi_tensor = y_to_xi(y_tensor, model.get_mapping_scale())
    require(float(xi_tensor.abs().max()) <= float(model.xi_max) + 1e-9, f"xi outside domain {target_id}")
    alpha_tensor = torch.full_like(y_tensor, target["alpha"])
    mach_tensor = torch.full_like(y_tensor, target["Mach"])
    with torch.inference_mode():
        cr_tensor, ci_tensor = model.get_spectrum(alpha_tensor[:1], mach_tensor[:1])
        raw = model(xi_tensor, alpha_tensor, mach_tensor).cpu().numpy()
    cr_pred = float(cr_tensor.reshape(-1)[0])
    ci_pred = float(ci_tensor.reshape(-1)[0])

    if target["parent"] == "PINN_02":
        require(raw.shape == (NGRID, 4), "direct modal output shape drift")
        p_pred_unaligned = raw[:, 0] + 1j * raw[:, 1]
        pprime_pred_unaligned = raw[:, 2] + 1j * raw[:, 3]
        kappa_pred = q_pred = log_amp_pred = phase_pred = None
    else:
        require(raw.shape == (NGRID, 3), "Riccati modal output shape drift")
        kappa_pred, q_pred, log_amp_pred = raw.T
        phase_pred = np.zeros(NGRID)
        phase_pred[1:] = np.cumsum(0.5 * (q_pred[1:] + q_pred[:-1]) * np.diff(GRID))
        phase_pred -= phase_pred[NGRID // 2]
        p_pred_unaligned = np.exp(np.clip(log_amp_pred, -70.0, 70.0) + 1j * phase_pred)
        pprime_pred_unaligned = p_pred_unaligned * (kappa_pred + 1j * q_pred)

    alignment = np.vdot(p_pred_unaligned[mask], p_ref[mask]) / np.vdot(
        p_pred_unaligned[mask], p_pred_unaligned[mask]
    )
    p_pred = alignment * p_pred_unaligned
    pprime_pred = alignment * pprime_pred_unaligned
    metrics = {
        "p_rel_l2": float(np.linalg.norm(p_pred[mask] - p_ref[mask]) / np.linalg.norm(p_ref[mask])),
        "p_overlap": overlap(p_pred_unaligned[mask], p_ref[mask]),
        "dp_overlap": overlap(pprime_pred_unaligned[mask], pprime_ref[mask]),
        "mask_n": int(mask.sum()),
    }
    metrics["modal_pass"] = int(
        metrics["p_rel_l2"] <= 0.35
        and metrics["p_overlap"] >= 0.9
        and metrics["dp_overlap"] >= 0.8
    )

    spectral_delta = max(abs(cr_pred - float(archived["cr_pred"])), abs(ci_pred - float(archived["ci_pred"])))
    metric_deltas = {
        key: abs(metrics[key] - float(archived[key]))
        for key in ("p_rel_l2", "p_overlap", "dp_overlap")
    }
    checks = {
        "checkpoint_sha256_pass": True,
        "mode_sha256_pass": True,
        "spectral_max_abs_delta": spectral_delta,
        "spectral_tolerance_abs": 5e-5,
        "spectral_reproduction_pass": spectral_delta <= 5e-5,
        "metric_abs_deltas": metric_deltas,
        "metric_tolerance_abs": 1e-5,
        "metric_tolerance_rel": 2e-5,
        "metrics_reproduction_pass": all(
            math.isclose(metrics[key], float(archived[key]), abs_tol=1e-5, rel_tol=2e-5)
            for key in ("p_rel_l2", "p_overlap", "dp_overlap")
        ),
        "mask_reproduction_pass": metrics["mask_n"] == int(archived["mask_n"]),
        "classification_reproduction_pass": metrics["modal_pass"] == int(archived["modal_pass"]),
        "single_alignment_factor_for_pressure_and_derivative": True,
        "grid_pass": len(GRID) == 241 and GRID[0] == -12.0 and GRID[-1] == 12.0,
    }
    checks["accepted"] = all(
        checks[key]
        for key in (
            "spectral_reproduction_pass",
            "metrics_reproduction_pass",
            "mask_reproduction_pass",
            "classification_reproduction_pass",
            "grid_pass",
        )
    )

    arrays = {
        "target_id": np.asarray(target_id),
        "Mach": np.asarray(target["Mach"]),
        "alpha": np.asarray(target["alpha"]),
        "y": GRID,
        "xi": xi_tensor.cpu().numpy().reshape(-1),
        "mask": mask,
        "p_ref": p_ref,
        "pprime_ref": pprime_ref,
        "kappa_ref": kappa_ref,
        "q_ref": q_ref,
        "p_pred_unaligned": p_pred_unaligned,
        "pprime_pred_unaligned": pprime_pred_unaligned,
        "alignment_factor": np.asarray(alignment),
        "p_pred": p_pred,
        "pprime_pred": pprime_pred,
    }
    if kappa_pred is not None:
        arrays.update(
            kappa_pred=kappa_pred,
            q_pred=q_pred,
            log_amp_pred=log_amp_pred,
            phase_pred=phase_pred,
        )
    else:
        arrays["raw_direct_channels"] = raw

    metadata = {
        "target_id": target_id,
        **target,
        "checkpoint_path": str(checkpoint_path.relative_to(ROOT)),
        "reference_mode_path": str(mode_path.relative_to(ROOT)),
        "checkpoint_config_path": str((ROOT / "02_PIPELINES/REFERENCE" / target["parent"] / "resolved_config.json").relative_to(ROOT)),
        "classical_eigenvalue": {"cr": float(archived["cr_ref"]), "ci": float(archived["ci_ref"])},
        "archived_neural_eigenvalue": {"cr": float(archived["cr_pred"]), "ci": float(archived["ci_pred"])},
        "reproduced_neural_eigenvalue": {"cr": cr_pred, "ci": ci_pred},
        "archived_metrics": {
            key: (int(archived[key]) if key in {"mask_n", "modal_pass"} else float(archived[key]))
            for key in ("p_rel_l2", "p_overlap", "dp_overlap", "mask_n", "modal_pass")
        },
        "reproduced_metrics": metrics,
        "alignment_factor": {"real": float(alignment.real), "imag": float(alignment.imag)},
        "checks": checks,
        "dtype": str(dtype),
        "device": "cpu",
        "inference_only": True,
        "checkpoint_embedded_config_matches_resolved_config": checkpoint_config == json.loads(
            (ROOT / "02_PIPELINES/REFERENCE" / target["parent"] / "resolved_config.json").read_text()
        ),
    }
    return arrays, metadata


def write_target_csv(path: Path, target_id: int, target: dict, arrays: dict) -> None:
    columns = [
        "target_id", "role", "parent", "candidate", "Mach", "alpha", "y", "xi", "mask",
        "p_ref_real", "p_ref_imag", "pprime_ref_real", "pprime_ref_imag",
        "p_pred_unaligned_real", "p_pred_unaligned_imag",
        "pprime_pred_unaligned_real", "pprime_pred_unaligned_imag",
        "p_pred_real", "p_pred_imag", "pprime_pred_real", "pprime_pred_imag",
        "kappa_ref", "q_ref", "kappa_pred", "q_pred", "log_amp_pred", "phase_pred",
    ]
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for index in range(NGRID):
            row = {
                "target_id": target_id,
                "role": target["role"],
                "parent": target["parent"],
                "candidate": target["candidate"],
                "Mach": target["Mach"],
                "alpha": target["alpha"],
                "y": arrays["y"][index],
                "xi": arrays["xi"][index],
                "mask": int(arrays["mask"][index]),
                "p_ref_real": arrays["p_ref"][index].real,
                "p_ref_imag": arrays["p_ref"][index].imag,
                "pprime_ref_real": arrays["pprime_ref"][index].real,
                "pprime_ref_imag": arrays["pprime_ref"][index].imag,
                "p_pred_unaligned_real": arrays["p_pred_unaligned"][index].real,
                "p_pred_unaligned_imag": arrays["p_pred_unaligned"][index].imag,
                "pprime_pred_unaligned_real": arrays["pprime_pred_unaligned"][index].real,
                "pprime_pred_unaligned_imag": arrays["pprime_pred_unaligned"][index].imag,
                "p_pred_real": arrays["p_pred"][index].real,
                "p_pred_imag": arrays["p_pred"][index].imag,
                "pprime_pred_real": arrays["pprime_pred"][index].real,
                "pprime_pred_imag": arrays["pprime_pred"][index].imag,
                "kappa_ref": arrays["kappa_ref"][index],
                "q_ref": arrays["q_ref"][index],
                "kappa_pred": arrays.get("kappa_pred", [""] * NGRID)[index],
                "q_pred": arrays.get("q_pred", [""] * NGRID)[index],
                "log_amp_pred": arrays.get("log_amp_pred", [""] * NGRID)[index],
                "phase_pred": arrays.get("phase_pred", [""] * NGRID)[index],
            }
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output.resolve()
    require(output == OUT.resolve(), "F04 exporter writes only to the frozen F04 data directory")

    expected_outputs = []
    for target_id in ORDER:
        expected_outputs.extend(
            [
                output / f"F04_TARGET_{target_id:04d}_FIELDS.npz",
                output / f"F04_TARGET_{target_id:04d}_FIELDS.csv",
                output / f"F04_TARGET_{target_id:04d}_METADATA.json",
            ]
        )
    expected_outputs.extend([output / "F04_REPRODUCTION_CHECKS.json", output / "F04_ENVIRONMENT.json"])
    require(not any(path.exists() for path in expected_outputs), "refusing to overwrite an existing F04 inference export")

    for path in (POINTWISE, ROUTING, REGISTRY, ARCH, DIRECT_ARCH, MAPPING, SCORER_RICCATI, SCORER_DIRECT):
        require(path.is_file(), f"missing frozen source {path}")
    pointwise = {int(row["target_id"]): row for row in read_csv(POINTWISE)}
    routing = {int(row["target_id"]): row for row in read_csv(ROUTING)}
    registry = {
        row["parent"]: row
        for row in read_csv(REGISTRY)
        if row["atlas"] == "REFERENCE" and row["parent"] in {target["parent"] for target in TARGETS.values()}
    }
    require(set(registry) == {"PINN_01", "PINN_02", "PINN_09"}, "REFERENCE registry rows incomplete")
    for target_id, target in TARGETS.items():
        require(target_id in pointwise and target_id in routing, f"target missing from frozen tables {target_id}")
        for source in (pointwise[target_id], routing[target_id]):
            require(source["parent"] == target["parent"], f"frozen route drift {target_id}")
            require(source["selected_checkpoint_name"] == target["candidate"], f"candidate drift {target_id}")
            require(abs(float(source["Mach"]) - target["Mach"]) <= 5e-10, f"Mach drift {target_id}")
            require(abs(float(source["alpha"]) - target["alpha"]) <= 5e-10, f"alpha drift {target_id}")
        require(registry[target["parent"]]["checkpoint_sha256"] == target["checkpoint_sha256"], f"registry checkpoint drift {target_id}")

    global_module, direct_module = load_architectures()
    results = {}
    arrays_by_target = {}
    for target_id in ORDER:
        arrays, metadata = infer_one(target_id, TARGETS[target_id], global_module, direct_module, pointwise[target_id])
        results[str(target_id)] = metadata
        arrays_by_target[target_id] = arrays
    require(all(item["checks"]["accepted"] for item in results.values()), "reproduction checks failed; no F04 field bundle written")

    output.mkdir(parents=True, exist_ok=True)
    for target_id in ORDER:
        arrays = arrays_by_target[target_id]
        np.savez_compressed(output / f"F04_TARGET_{target_id:04d}_FIELDS.npz", **arrays)
        write_target_csv(output / f"F04_TARGET_{target_id:04d}_FIELDS.csv", target_id, TARGETS[target_id], arrays)
        (output / f"F04_TARGET_{target_id:04d}_METADATA.json").write_text(
            json.dumps(results[str(target_id)], indent=2, sort_keys=True, default=json_default) + "\n", encoding="utf-8"
        )

    checks = {
        "status": "PASS",
        "targets": results,
        "protocol": {
            "grid": "linspace(-12, 12, 241)",
            "mask": "abs(p_ref_grid) >= 0.02 * max(abs(p_full_reference))",
            "alignment": "vdot(p_pred_unaligned[mask], p_ref[mask]) / vdot(p_pred_unaligned[mask], p_pred_unaligned[mask])",
            "alignment_application": "same unique complex factor applied to pressure and physical derivative",
            "spectral_tolerance_abs": 5e-5,
            "metric_tolerance_abs": 1e-5,
            "metric_tolerance_rel": 2e-5,
            "mask_and_pass_classification": "exact",
        },
        "source_hashes": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (POINTWISE, ROUTING, REGISTRY, ARCH, DIRECT_ARCH, MAPPING, SCORER_RICCATI, SCORER_DIRECT)
        },
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "no_training": True,
        "no_optimization": True,
        "no_shooting": True,
        "no_new_classical_calculation": True,
    }
    (output / "F04_REPRODUCTION_CHECKS.json").write_text(
        json.dumps(checks, indent=2, sort_keys=True, default=json_default) + "\n", encoding="utf-8"
    )
    environment = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": "cpu",
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "inference_mode": True,
    }
    (output / "F04_ENVIRONMENT.json").write_text(
        json.dumps(environment, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(
        {"status": "PASS", "targets": {key: value["checks"] for key, value in results.items()}},
        indent=2,
        default=json_default,
    ))


if __name__ == "__main__":
    main()
