#!/usr/bin/env python3
"""Strict, read-only structural validation of the three historical canaries."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import traceback


CANARIES = {
    "P1_TERMINAL_CANARY": {
        "config": "results/p1/fixed_M_alpha_snapshot/frozen_campaign/runs_20k/seed_1234/config.csv",
        "alpha_min": 0.5, "alpha_max": 0.5, "variant": "physics_only",
    },
    "P2_PHYSICS_CANARY": {
        "config": "results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/runs/physics_only/seed_1234/config.csv",
        "alpha_min": 0.1, "alpha_max": 0.8, "variant": "physics_only",
    },
    "P2_HYBRID_CANARY": {
        "config": "results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/runs/hybrid/seed_1234/config.csv",
        "alpha_min": 0.1, "alpha_max": 0.8, "variant": "hybrid",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def torch_load(torch, path: Path, device: str):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def unwrap(payload):
    if not isinstance(payload, dict):
        raise TypeError(f"checkpoint payload is {type(payload).__name__}, expected dict")
    for key in ("model_state_dict", "state_dict", "model"):
        value = payload.get(key)
        if isinstance(value, dict):
            return value, key
    return payload, "ROOT"


def assert_config(row, canary_id: str, expected: dict) -> None:
    def number(name): return float(row[name])
    def integer(name): return int(row[name])
    failures = []
    checks = {
        "seed": integer("seed") == 1234,
        "mach": number("mach") == 0.5,
        "alpha_min": number("alpha_min") == expected["alpha_min"],
        "alpha_max": number("alpha_max") == expected["alpha_max"],
        "epochs": integer("epochs") == 20000,
        "hidden_dim": integer("hidden_dim") == 160,
        "mode_depth": integer("mode_depth") == 4,
        "ci_depth": integer("ci_depth") == 2,
        "mode_representation": str(row["mode_representation"]) == "riccati",
        "mode_experts": integer("mode_experts") == 2,
        "alpha_split_threshold": number("alpha_split_threshold") == 0.4,
        "learning_rate": number("learning_rate") == 1e-3,
        "grad_clip_norm": number("grad_clip_norm") == 1.0,
    }
    if canary_id == "P1_TERMINAL_CANARY":
        checks["w_ci_supervision"] = number("w_ci_supervision") == 0.0
        checks["w_gamma_supervision"] = number("w_riccati_gamma_supervision") == 0.0
    elif expected["variant"] == "physics_only":
        checks["w_ci_supervision"] = number("w_ci_supervision") == 0.0
        checks["w_gamma_supervision"] = number("w_riccati_gamma_supervision") == 0.0
    else:
        checks["w_ci_supervision"] = number("w_ci_supervision") == 5.0
        checks["w_gamma_supervision"] = number("w_riccati_gamma_supervision") == 1.0
    failures.extend(name for name, passed in checks.items() if not passed)
    if failures:
        raise AssertionError(f"frozen config mismatch: {failures}")


def main() -> int:
    args = parse_args()
    package = args.package_root.resolve()
    reconstruction = package / "src/pinn/reconstruction/P12_PINN_TRAINER_V1"
    manifest = reconstruction / "HPC_VALIDATION_V1/CHECKPOINT_LOCATIONS.csv"
    if not manifest.is_file():
        raise SystemExit(f"missing manifest: {manifest}")
    sys.path.insert(0, str(reconstruction))
    import pandas as pd
    import torch
    from kh_subsonic_pinn import build_fixed_mach_model_from_config, load_fixed_mach_state_dict_compat

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = list(csv.DictReader(manifest.open(newline="", encoding="utf-8")))
    results = []
    for row in rows:
        canary_id = row["requirement_id"]
        expected = CANARIES[canary_id]
        checkpoint = args.checkpoint_dir / f"{canary_id}.pt"
        state = None
        config = None
        result = {
            "requirement_id": canary_id, "checkpoint": str(checkpoint),
            "size_status": "FAIL", "sha256_status": "FAIL", "config_status": "FAIL",
            "strict_load_status": "FAIL", "compat_diagnostic": "NOT_RUN",
            "smoke_inference_status": "FAIL", "overall_status": "FAIL",
            "tensor_count": "", "parameter_count": "", "error": "",
        }
        schema = {"requirement_id": canary_id, "checkpoint": str(checkpoint)}
        try:
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            size = checkpoint.stat().st_size
            got_hash = sha256(checkpoint)
            result["size_status"] = "PASS" if size == int(row["expected_size_bytes"]) else f"FAIL:{size}"
            result["sha256_status"] = "PASS" if got_hash == row["expected_sha256"] else f"FAIL:{got_hash}"
            if result["size_status"] != "PASS" or result["sha256_status"] != "PASS":
                raise AssertionError("checkpoint provenance mismatch")

            config_path = package / expected["config"]
            config = pd.read_csv(config_path).iloc[0]
            assert_config(config, canary_id, expected)
            result["config_status"] = "PASS"
            model = build_fixed_mach_model_from_config(config).to(args.device)
            model.mach = float(config["mach"])
            payload = torch_load(torch, checkpoint, args.device)
            state, wrapper = unwrap(payload)
            schema["wrapper"] = wrapper
            schema["state_dict"] = {
                key: {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
                for key, value in state.items()
            }
            schema["expected_state_dict"] = {key: list(value.shape) for key, value in model.state_dict().items()}
            result["tensor_count"] = len(state)
            result["parameter_count"] = sum(value.numel() for value in state.values())

            # This is deliberately the native strict loader: no key rewriting,
            # no alias suppression, and no strict=False fallback.
            model.load_state_dict(state, strict=True)
            result["strict_load_status"] = "PASS"
            model.eval()
            alpha = torch.tensor([[expected["alpha_min"]], [expected["alpha_max"]]], dtype=torch.float32, device=args.device)
            xi = torch.tensor([[-0.2], [0.2]], dtype=torch.float32, device=args.device)
            with torch.no_grad():
                prediction = model.predict(xi, alpha)
            def finite(value):
                if torch.is_complex(value):
                    return torch.isfinite(value.real).all() and torch.isfinite(value.imag).all()
                return torch.isfinite(value).all()
            if not all(finite(value) for value in prediction.values()):
                raise AssertionError("non-finite smoke inference")
            result["smoke_inference_status"] = "PASS"
            result["overall_status"] = "PASS"
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            schema["traceback"] = traceback.format_exc()
            # Compatibility remapping is diagnostic only. It can never turn a
            # failed native strict load into a strict compatibility PASS.
            try:
                if state is not None and config is not None:
                    diagnostic_model = build_fixed_mach_model_from_config(config).to(args.device)
                    load_fixed_mach_state_dict_compat(diagnostic_model, state, strict=True)
                    result["compat_diagnostic"] = "PASS_AFTER_REMAP_NOT_STRICT_EQUIVALENCE"
            except Exception as compat_exc:
                result["compat_diagnostic"] = f"FAIL:{type(compat_exc).__name__}:{compat_exc}"
        (args.output_dir / f"{canary_id}_schema.json").write_text(json.dumps(schema, indent=2, sort_keys=True), encoding="utf-8")
        results.append(result)

    summary = args.output_dir / "checkpoint_validation.csv"
    with summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    print(summary)
    failed = [row["requirement_id"] for row in results if row["overall_status"] != "PASS"]
    if failed:
        print("STRICT_INCOMPATIBLE:" + ",".join(failed), file=sys.stderr)
        return 1
    print("STRICT_CHECKPOINT_COMPATIBILITY=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
