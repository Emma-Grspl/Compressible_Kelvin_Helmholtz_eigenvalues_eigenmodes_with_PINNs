#!/usr/bin/env python3
"""Numerically compare strict-loaded canaries with immutable frozen outputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


CANARIES = {
    "P1_TERMINAL_CANARY": ("P1", "physics_only", "results/p1/fixed_M_alpha_snapshot/frozen_campaign/runs_20k/seed_1234/config.csv"),
    "P2_PHYSICS_CANARY": ("P2", "physics_only", "results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/runs/physics_only/seed_1234/config.csv"),
    "P2_HYBRID_CANARY": ("P2", "hybrid", "results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/runs/hybrid/seed_1234/config.csv"),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--strict-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--atol-ci", type=float, default=1e-6)
    parser.add_argument("--rtol-ci", type=float, default=1e-6)
    return parser.parse_args()


def torch_load(torch, path: Path, device: str):
    try: return torch.load(path, map_location=device, weights_only=False)
    except TypeError: return torch.load(path, map_location=device)


def unwrap(payload):
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(payload, dict) and isinstance(payload.get(key), dict): return payload[key]
    return payload


def add(rows, canary, metric, alpha, expected, predicted, atol, rtol):
    absolute = abs(predicted - expected)
    relative = absolute / max(abs(expected), 1e-30)
    passed = absolute <= atol + rtol * abs(expected)
    rows.append({"requirement_id": canary, "metric": metric, "alpha": alpha,
                 "expected": expected, "predicted": predicted, "abs_diff": absolute,
                 "rel_diff": relative, "atol": atol, "rtol": rtol, "status": "PASS" if passed else "FAIL"})
    return passed


def main() -> int:
    args = parse_args()
    package = args.package_root.resolve()
    reconstruction = package / "src/pinn/reconstruction/P12_PINN_TRAINER_V1"
    sys.path.insert(0, str(reconstruction))
    import pandas as pd
    import torch
    from kh_subsonic_pinn import build_fixed_mach_model_from_config

    strict = list(csv.DictReader(args.strict_summary.open(newline="", encoding="utf-8")))
    strict_status = {row["requirement_id"]: row["strict_load_status"] for row in strict}
    missing = [key for key in CANARIES if strict_status.get(key) != "PASS"]
    if missing: raise SystemExit("strict checkpoint validation did not pass: " + ",".join(missing))
    if args.device == "cuda" and not torch.cuda.is_available(): raise SystemExit("CUDA requested but unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    models = {}
    configs = {}
    for canary, (_, _, config_rel) in CANARIES.items():
        config = pd.read_csv(package / config_rel).iloc[0]
        model = build_fixed_mach_model_from_config(config).to(args.device)
        model.mach = float(config["mach"])
        state = unwrap(torch_load(torch, args.checkpoint_dir / f"{canary}.pt", args.device))
        model.load_state_dict(state, strict=True)
        model.eval(); models[canary] = model; configs[canary] = config

    rows = []; all_pass = True; convention = {}
    p1_history = pd.read_csv(package / "results/p1/fixed_M_alpha_snapshot/frozen_campaign/runs_20k/seed_1234/history.csv")
    p1_final = p1_history.loc[p1_history["epoch"] == 20000].iloc[0]
    p1_model = models["P1_TERMINAL_CANARY"]
    p1_alpha = torch.tensor([[0.5]], dtype=torch.float32, device=args.device)
    with torch.no_grad(): p1_ci = float(p1_model.get_ci(p1_alpha).cpu().item())
    all_pass &= add(rows, "P1_TERMINAL_CANARY", "ci_mid", 0.5, float(p1_final["ci_mid"]), p1_ci, args.atol_ci, args.rtol_ci)
    with torch.no_grad():
        p1_norm = float(p1_model.normalize_alpha(p1_alpha).cpu().item())
        p1_c = p1_model.get_complex_phase_velocity(p1_alpha).cpu().item()
    convention["P1_TERMINAL_CANARY"] = {"normalize_alpha_0.5": p1_norm, "c_real": p1_c.real, "c_imag": p1_c.imag,
                                         "mode_representation": p1_model.mode_representation,
                                         "status": "PASS" if p1_norm == -1.0 and p1_c.real == 0.0 and p1_model.mode_representation == "riccati" else "FAIL"}

    spectral_path = package / "results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_spectral_points.csv"
    spectral = pd.read_csv(spectral_path)
    for canary, variant in (("P2_PHYSICS_CANARY", "physics_only"), ("P2_HYBRID_CANARY", "hybrid")):
        reference = spectral.loc[(spectral["variant"] == variant) & (spectral["seed"] == 1234)].copy()
        if len(reference) != 121: raise AssertionError(f"{canary}: expected 121 spectral rows, got {len(reference)}")
        alpha = torch.tensor(reference[["alpha"]].to_numpy(), dtype=torch.float32, device=args.device)
        with torch.no_grad(): predicted = models[canary].get_ci(alpha).cpu().numpy()[:, 0]
        for (_, ref), pred in zip(reference.iterrows(), predicted):
            all_pass &= add(rows, canary, "ci_pred", float(ref["alpha"]), float(ref["ci_pred"]), float(pred), args.atol_ci, args.rtol_ci)
            recomputed_abs = abs(float(pred) - float(ref["ci_ref"]))
            recomputed_rel = recomputed_abs / max(abs(float(ref["ci_ref"])), 1e-30)
            all_pass &= add(rows, canary, "ci_abs_error", float(ref["alpha"]), float(ref["ci_abs_error"]), recomputed_abs, args.atol_ci, args.rtol_ci)
            all_pass &= add(rows, canary, "ci_rel_error", float(ref["alpha"]), float(ref["ci_rel_error"]), recomputed_rel, args.atol_ci, args.rtol_ci)
        endpoints = torch.tensor([[0.1], [0.8]], dtype=torch.float32, device=args.device)
        with torch.no_grad(): normalized = models[canary].normalize_alpha(endpoints).cpu().numpy()[:, 0].tolist()
        normalized_ok = max(abs(normalized[0] + 1.0), abs(normalized[1] - 1.0)) <= 1e-6
        convention[canary] = {"normalize_alpha_endpoints": normalized, "c_real": 0.0,
                              "mode_representation": models[canary].mode_representation,
                              "status": "PASS" if normalized_ok and models[canary].mode_representation == "riccati" else "FAIL"}

    if any(item["status"] != "PASS" for item in convention.values()): all_pass = False
    comparison = args.output_dir / "frozen_inference_comparison.csv"
    with comparison.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {
        "status": "RECONSTRUCTED_INFERENCE_VALIDATED_SPECTRAL_ONLY" if all_pass else "FAILED",
        "device": args.device, "atol_ci": args.atol_ci, "rtol_ci": args.rtol_ci,
        "comparisons": len(rows), "failed_comparisons": sum(row["status"] == "FAIL" for row in rows),
        "conventions": convention,
        "modal_validation": {
            "status": "BLOCKED_RAW_REFERENCE_ABSENT",
            "reason": "P2 frozen tables retain derived modal errors but no raw terminal kappa/q profiles; P1 raw profiles concern the 10k checkpoint, not this 20k canary. No divergent classical solver is substituted."
        },
        "training_validation": {
            "status": "STRUCTURE_ONLY",
            "reason": "Unit tests cover residual/loss/backpropagation; no full training was launched and historical loss-state evidence is absent."
        },
    }
    (args.output_dir / "inference_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
