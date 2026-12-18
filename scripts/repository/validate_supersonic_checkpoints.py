#!/usr/bin/env python3
"""Strict CPU loading audit for the 17 canonical supersonic REFERENCE experts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
SUP = ROOT / "supersonic"
REGISTRY = SUP / "provenance/manifests/MODEL_REGISTRY.csv"
ARCH = SUP / "scripts/pipelines/SHARED_DEPENDENCIES/objects/3ebb0362c92853c0d7bafcb3bab7a7b2c00c4a471d45765a0d289e1f675556f7/kh_supersonic_global_kappa_q_logamp.py"
DIRECT_ARCH = SUP / "scripts/pipelines/SHARED_DEPENDENCIES/objects/f98d134c0f81494ddd7ecef06f13cc2047221dbe9157183d60373943f9ad0049/kh_direct_model_v1.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def import_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def architectures():
    global_module = import_file(ARCH, "kh_sup_strict_global")
    src = sys.modules.setdefault("src", types.ModuleType("src"))
    models = sys.modules.setdefault("src.models", types.ModuleType("src.models"))
    setattr(src, "models", models)
    sys.modules["src.models.kh_supersonic_global_kappa_q_logamp"] = global_module
    setattr(models, "kh_supersonic_global_kappa_q_logamp", global_module)
    direct_module = import_file(DIRECT_ARCH, "kh_sup_strict_direct")
    return global_module, direct_module


def model_kwargs(config: dict) -> dict:
    model = config["model"]
    return {
        "alpha_min": float(config["alpha_min"]),
        "alpha_max": float(config["alpha_max"]),
        "mach_min": float(config["mach_min"]),
        "mach_max": float(config["mach_max"]),
        "xi_max": float(model["xi_max"]),
        "mapping_scale": float(model["mapping_scale"]),
        "spectral_width": int(model["spectral_width"]),
        "spectral_depth": int(model["spectral_depth"]),
        "modal_width": int(model["modal_width"]),
        "modal_depth": int(model["modal_depth"]),
        "n_frequencies": int(model["n_frequencies"]),
        "mode_experts": int(model["mode_experts"]),
        "cr_min": float(model["cr_min"]),
        "cr_max": float(model["cr_max"]),
        "ci_floor": float(model["ci_floor"]),
        "ci_max": float(model["ci_max"]),
    }


def validate() -> list[dict[str, object]]:
    global_module, direct_module = architectures()
    rows = [row for row in csv.DictReader(REGISTRY.open(newline="", encoding="utf-8")) if row["atlas"] == "REFERENCE"]
    if len(rows) != 17:
        raise RuntimeError(f"Expected 17 REFERENCE experts, found {len(rows)}")
    results: list[dict[str, object]] = []
    for row in rows:
        parts = Path(row["checkpoint_path"]).parts
        if parts[0] != "01_CHECKPOINTS":
            raise RuntimeError(row["checkpoint_path"])
        path = SUP / "atlas/checkpoints" / Path(*parts[1:])
        result: dict[str, object] = {"parent": row["parent"], "checkpoint": path.relative_to(ROOT).as_posix()}
        try:
            actual_hash = sha256(path)
            if actual_hash != row["checkpoint_sha256"]:
                raise RuntimeError("SHA-256 mismatch")
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            config = checkpoint["config"]
            if row["parent"] == "PINN_02":
                if config.get("modal_representation") != "p_scaled":
                    raise RuntimeError("PINN_02 representation mismatch")
                model = direct_module.KHSupersonicDirectPINN(
                    variant=config["modal_representation"], **model_kwargs(config)
                )
            else:
                model = global_module.KHSupersonicGlobalPINN(**model_kwargs(config))
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            finite = all(torch.isfinite(parameter).all().item() for parameter in model.parameters())
            if not finite:
                raise RuntimeError("non-finite parameter")
            result.update(status="PASS", sha256=actual_hash, parameter_count=sum(p.numel() for p in model.parameters()), error="")
        except Exception as exc:
            result.update(status="FAIL", sha256="", parameter_count="", error=f"{type(exc).__name__}: {exc}")
        results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = validate()
    status = "PASS" if all(row["status"] == "PASS" for row in results) else "FAIL"
    payload = {
        "status": status,
        "expected_experts": 17,
        "passed_experts": sum(row["status"] == "PASS" for row in results),
        "strict_state_dict_loading": True,
        "device": "cpu",
        "scientific_inference_performed": False,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "results"}, indent=2))
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
