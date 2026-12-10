"""Deferred comparisons against historical loss states and recorded metrics.

Nothing in this module launches training.  The tests skip until explicit,
read-only evidence paths are supplied through environment variables.
"""
from __future__ import annotations

import csv
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import torch
    TORCH = True
except Exception:
    TORCH = False


def _rows_by_key(path: str, key_columns: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise AssertionError(f"empty metrics CSV: {path}")
    missing = set(key_columns) - set(rows[0])
    if missing:
        raise AssertionError(f"missing key columns {sorted(missing)} in {path}")
    keyed = {tuple(row[column] for column in key_columns): row for row in rows}
    if len(keyed) != len(rows):
        raise AssertionError(f"duplicate metric keys in {path}")
    return keyed


class HistoricalOutputComparison(unittest.TestCase):
    @unittest.skipUnless(TORCH, "PyTorch unavailable")
    def test_saved_training_loss_state(self):
        """Recompute losses from an exported, immutable historical state.

        Expected payload keys are ``config``, ``model_state_dict``, ``batch``
        and ``expected_loss_terms``.  Batch values use the TrainingBatch field
        names.  This contract makes the future comparison independent of RNG.
        """
        path = os.environ.get("P12_HISTORICAL_LOSS_STATE")
        if not path:
            self.skipTest("P12_HISTORICAL_LOSS_STATE not set")
        from kh_subsonic_pinn import build_fixed_mach_model_from_config, load_fixed_mach_state_dict_compat
        from kh_subsonic_trainer import KHSubsonicTrainingConfig, TrainingBatch, compute_loss_terms

        payload = torch.load(path, map_location="cpu")
        required = {"config", "model_state_dict", "batch", "expected_loss_terms"}
        self.assertTrue(required.issubset(payload), required - set(payload))
        cfg = KHSubsonicTrainingConfig(**payload["config"])
        model = build_fixed_mach_model_from_config(cfg)
        load_fixed_mach_state_dict_compat(model, payload["model_state_dict"], strict=True)
        batch_values = {}
        for name, value in payload["batch"].items():
            tensor = value.detach().clone() if torch.is_tensor(value) else torch.as_tensor(value, dtype=torch.float32)
            if name in {"xi_interior", "xi_left", "xi_right"}:
                tensor.requires_grad_(True)
            batch_values[name] = tensor
        terms = compute_loss_terms(model, cfg, TrainingBatch(**batch_values))
        atol = float(os.environ.get("P12_LOSS_ATOL", "1e-6"))
        for name, expected in payload["expected_loss_terms"].items():
            self.assertIn(name, terms)
            self.assertAlmostEqual(float(terms[name].detach()), float(expected), delta=atol, msg=name)

    def test_recorded_metrics_table(self):
        recorded = os.environ.get("P12_RECORDED_METRICS_CSV")
        recomputed = os.environ.get("P12_RECOMPUTED_METRICS_CSV")
        if not recorded or not recomputed:
            self.skipTest("P12_RECORDED_METRICS_CSV and P12_RECOMPUTED_METRICS_CSV are required")
        keys = tuple(x.strip() for x in os.environ.get("P12_METRIC_KEYS", "variant,seed").split(",") if x.strip())
        left = _rows_by_key(recorded, keys)
        right = _rows_by_key(recomputed, keys)
        self.assertEqual(set(left), set(right))
        requested = os.environ.get("P12_METRIC_COLUMNS")
        columns = tuple(x.strip() for x in requested.split(",") if x.strip()) if requested else tuple(
            column for column in left[next(iter(left))] if column not in keys
        )
        atol = float(os.environ.get("P12_METRIC_ATOL", "1e-6"))
        for key in sorted(left):
            for column in columns:
                self.assertIn(column, right[key])
                self.assertAlmostEqual(float(left[key][column]), float(right[key][column]), delta=atol, msg=f"{key}:{column}")


if __name__ == "__main__":
    unittest.main()
