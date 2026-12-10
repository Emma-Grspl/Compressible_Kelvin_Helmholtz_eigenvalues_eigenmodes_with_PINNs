"""Resolve frozen ATLAS.json entries against the canonical model directory.

ATLAS.json is a frozen provenance file and is intentionally not rewritten.
Its checkpoint values remain safe relative paths such as
``CHART/joint/model_state.pt``.  This adapter resolves those paths below the
repository's canonical ``models/p3_atlas/checkpoints`` directory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_WEIGHTS = REPOSITORY_ROOT / "models/p3_atlas/checkpoints"
CANONICAL_P3_SEALED_TEST = REPOSITORY_ROOT / "data/p3/sealed_test2000_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_checkpoint(relative_checkpoint: str) -> Path:
    """Return a safe canonical checkpoint path for one frozen atlas entry."""
    relative = Path(relative_checkpoint)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe atlas checkpoint path: {relative_checkpoint}")
    candidate = CANONICAL_WEIGHTS / relative
    if CANONICAL_WEIGHTS not in candidate.parents:
        raise ValueError(f"checkpoint escapes canonical root: {relative_checkpoint}")
    return candidate


def canonical_p3_test_profile(test_id: str) -> Path:
    """Return the canonical P3 NPZ for a validated ``T2000_NNNN`` identifier."""
    if len(test_id) != 10 or not test_id.startswith("T2000_") or not test_id[6:].isdigit():
        raise ValueError(f"invalid P3 test identifier: {test_id}")
    return CANONICAL_P3_SEALED_TEST / "labels" / f"{test_id}.npz"


def validate_atlas(atlas_path: Path) -> dict[str, object]:
    """Validate 50 relative references and their frozen SHA256 values."""
    payload = json.loads(atlas_path.read_text(encoding="utf-8"))
    models = payload.get("models")
    if not isinstance(models, list) or len(models) != 50:
        raise ValueError("canonical atlas must contain exactly 50 models")
    failures = []
    for model in models:
        checkpoint = canonical_checkpoint(model["checkpoint"])
        if not checkpoint.is_file():
            failures.append({"checkpoint": str(checkpoint), "problem": "MISSING"})
        elif _sha256(checkpoint) != model.get("sha256"):
            failures.append({"checkpoint": str(checkpoint), "problem": "SHA256_MISMATCH"})
    return {
        "atlas": atlas_path.relative_to(REPOSITORY_ROOT).as_posix(),
        "models": len(models),
        "canonical_weights_root": CANONICAL_WEIGHTS.relative_to(REPOSITORY_ROOT).as_posix(),
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
    }
