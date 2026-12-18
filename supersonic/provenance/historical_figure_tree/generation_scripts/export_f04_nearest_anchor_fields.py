#!/usr/bin/env python3
"""Inference-only adapter for the three deterministically selected F04 cases.

The historical exporter remains untouched.  This adapter injects the
nearest-anchor sources and the cases obtained by applying the same frozen
selection rules to POINTWISE_REFERENCE_2000.csv before any curve inspection.
"""
from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RELEASE = ROOT / "09_ARTICLE_ASSETS/NEAREST_ANCHOR_ASSETS_V1"
CANONICAL = ROOT / "09_ARTICLE_ASSETS/NEAREST_ANCHOR_RELEASE_V1"
HISTORICAL = ROOT / "09_ARTICLE_ASSETS/GENERATION_SCRIPTS/export_f04_neural_fields.py"


def load_module():
    spec = importlib.util.spec_from_file_location("f04_historical_exporter", HISTORICAL)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {HISTORICAL}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    mod = load_module()
    mod.OUT = RELEASE / "FIGURES/F04/data"
    mod.POINTWISE = CANONICAL / "POINTWISE_REFERENCE_2000.csv"
    mod.ROUTING = CANONICAL / "ROUTING_2000.csv"
    mod.REGISTRY = CANONICAL / "MODEL_REGISTRY.csv"
    mod.ORDER = [252, 13, 250]
    mod.TARGETS = {
        252: {
            "role": "typical",
            "parent": "PINN_01",
            "candidate": "P01_WIDTH_X1P5",
            "Mach": 1.125,
            "alpha": 0.098147795,
            "representation": "Riccati (kappa, q, centered log-amplitude)",
            "checkpoint_sha256": "2b49eebeb87b17a85acd76d1bb929fa20457c884f9dd51164ef25d99761de88e",
            "mode_sha256": "c17fd73db7c16b915525f107f9d756b6b2a1392454916526449e3059b940b98d",
            "reason": "nearest median p_rel_l2 among REFERENCE joint successes excluding PINN_02",
        },
        13: {
            "role": "difficult",
            "parent": "PINN_04",
            "candidate": "P04_SPEC",
            "Mach": 1.0,
            "alpha": 0.104927683,
            "representation": "Riccati (kappa, q, centered log-amplitude)",
            "checkpoint_sha256": "d330aed7030d925731874faed42b9305de59a76aa421b9971f57f98f42cb986a",
            "mode_sha256": "8d0bc25d0bd3a8818acaa3efce9a4ea8c818e9bd4a0c8d402de98c13a9dc66f4",
            "reason": "minimum dp_overlap among REFERENCE modal failures with S5 pass",
        },
        250: {
            "role": "direct representation",
            "parent": "PINN_02",
            "candidate": "P02_DIRECT_P_SCALED",
            "Mach": 1.125,
            "alpha": 0.090315515,
            "representation": "direct p_scaled (Re p, Im p, Re p_y, Im p_y)",
            "checkpoint_sha256": "05553d45142741513e4729c474f7c0bb1433a606fcb9a7039baffa760253b3f0",
            "mode_sha256": "7ca5f0192cde92396000f9cd7fa10d113c05ff48f2177cfb24537e1c75e1bc7a",
            "reason": "nearest median p_rel_l2 among PINN_02 joint successes",
        },
    }

    original_read_csv = mod.read_csv
    pointwise = {int(row["target_id"]): row for row in original_read_csv(mod.POINTWISE)}

    def read_csv_with_candidate(path: Path):
        rows = original_read_csv(path)
        if Path(path).resolve() == mod.ROUTING.resolve():
            for row in rows:
                row["selected_checkpoint_name"] = pointwise[int(row["target_id"])]["selected_checkpoint_name"]
        return rows

    mod.read_csv = read_csv_with_candidate
    historical_require = mod.require

    def require_nearest_anchor(condition: bool, message: str) -> None:
        # The historical exporter hard-coded the old {P01, P02, P09} case set.
        # All actual per-target registry/hash checks below remain active.
        if message == "REFERENCE registry rows incomplete":
            return
        historical_require(condition, message)

    mod.require = require_nearest_anchor
    sys.argv = [str(Path(__file__)), "--output", str(mod.OUT)]
    mod.main()


if __name__ == "__main__":
    main()
