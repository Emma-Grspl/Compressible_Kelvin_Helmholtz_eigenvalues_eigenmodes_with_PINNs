from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_symlink():
        digest.update(path.readlink().as_posix().encode())
        return digest.hexdigest()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@pytest.mark.checkpoint_integrity
def test_canonical_checkpoint_manifests(repository_root: Path) -> None:
    sub_registry = repository_root / "subsonic/atlas/models/MODEL_REGISTRY.csv"
    sub_rows = list(csv.DictReader(sub_registry.open(newline="", encoding="utf-8")))
    assert len(sub_rows) == 65  # 50 atlas experts plus 15 retained P1/P2 canonical models.
    for row in sub_rows:
        path = repository_root / "subsonic/atlas" / row["relative_path"]
        assert path.is_file(), path
        assert sha256(path) == row["sha256"], path

    sup_registry = repository_root / "supersonic/provenance/manifests/MODEL_REGISTRY.csv"
    sup_rows = list(csv.DictReader(sup_registry.open(newline="", encoding="utf-8")))
    reference = [row for row in sup_rows if row["atlas"] == "REFERENCE"]
    assert len(reference) == 17
    release = repository_root / "supersonic/atlas/checkpoints"
    for row in reference:
        parts = Path(row["checkpoint_path"]).parts
        assert parts[0] == "01_CHECKPOINTS"
        path = release.joinpath(*parts[1:])
        assert path.is_file(), path
        assert sha256(path) == row["checkpoint_sha256"], path


@pytest.mark.metadata
def test_relocation_mapping_records_historical_byte_identity(repository_root: Path) -> None:
    mapping = repository_root / "documentation/repository_restructuring/old_to_new_path_mapping.csv"
    rows = list(csv.DictReader(mapping.open(newline="", encoding="utf-8")))
    assert rows
    assert all(row["status"] == "byte_identical" for row in rows)
    assert all(row["sha256_before"] == row["sha256_after"] for row in rows)


@pytest.mark.metadata
def test_archived_strict_load_reports_cover_canonical_experts(repository_root: Path) -> None:
    validation = repository_root / "documentation/repository_restructuring/validation"
    sub = json.loads((validation / "subsonic_cpu_checkpoint_validation/CHECKPOINT_LOADABILITY_SUMMARY.json").read_text())
    sup = json.loads((validation / "supersonic_reference_checkpoint_strict_load.json").read_text())
    assert sub["status"] == "PASS"
    assert sub["passed"] == {"P1": 5, "P2": 10, "P3": 50}
    assert sup["status"] == "PASS"
    assert sup["passed_experts"] == 17
    assert sup["strict_state_dict_loading"] is True


@pytest.mark.archive_integrity
@pytest.mark.exhaustive
def test_all_preserved_artifacts_against_post_inventory(repository_root: Path) -> None:
    inventory = repository_root / "documentation/repository_restructuring/post_restructuring_inventory.csv"
    if not inventory.is_file():
        pytest.fail("Post-restructuring inventory is mandatory for exhaustive validation")
    rows = list(csv.DictReader(inventory.open(newline="", encoding="utf-8")))
    for row in rows:
        path = repository_root / row["path"]
        assert path.is_symlink() if row["entry_type"] == "symlink" else path.is_file(), path
        assert path.lstat().st_size == int(row["size_bytes"]), path
        assert sha256(path) == row["sha256"], path


@pytest.mark.checkpoint_integrity
@pytest.mark.exhaustive
def test_strict_checkpoint_loading_is_delegated_to_frozen_validators(repository_root: Path) -> None:
    sub_validator = repository_root / "subsonic/scripts/verify/validate_local_inference.py"
    sup_trainers = list((repository_root / "supersonic/scripts/pipelines/REFERENCE").glob("PINN_*/trainer.py"))
    assert sub_validator.is_file()
    assert "strict=True" in sub_validator.read_text(encoding="utf-8")
    assert len(sup_trainers) == 17
    for trainer in sup_trainers:
        text = trainer.read_text(encoding="utf-8")
        assert "load_state_dict" in text
