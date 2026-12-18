#!/usr/bin/env python3
"""Build the V2 minimal checkpoint recovery inventory from frozen receipts.

This is an inventory-only utility: it hashes existing files and never loads a
model, runs inference, or modifies a scientific release.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INPUT = Path("/private/tmp/checkpoint_audit_rows.csv")
OUTPUT = Path(__file__).with_name("MISSING_CANONICAL_CHECKPOINTS.csv")
PROVENANCE_ROOT = ROOT / "subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/extracted"
RESTORED_ROOT = Path(
    "/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC/01_FROZEN/"
    "ARTICLE_P4_RESTORED_ATLASES_20261211"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def configuration_path(receipt: Path, expert: str) -> Path:
    parts = receipt.parts
    run_index = parts.index("runs")
    base = Path(*parts[:run_index])
    return base / "configs" / "experts" / f"{expert}.json"


def main() -> None:
    rows = list(csv.DictReader(INPUT.open(newline="", encoding="utf-8")))
    if len(rows) != 450:
        raise RuntimeError(f"expected 450 frozen receipts, found {len(rows)}")

    provenance = json.loads((PROVENANCE_ROOT / "ORIGINAL_FILES.json").read_text(encoding="utf-8"))
    archived_by_sha = {item["sha256"]: item for item in provenance["checkpoints"]}
    if len(archived_by_sha) != 400:
        raise RuntimeError(f"expected 400 recovered variant checkpoints, found {len(archived_by_sha)}")

    fields = [
        "configuration", "budget", "seed", "expert",
        "expected_checkpoint_sha256", "expected_config_sha256",
        "receipt_path", "config_path", "config_hash_verified",
        "local_status", "verified_local_path", "local_archive_status",
        "remote_execution_path_recorded", "remote_availability_status",
        "recovery_required", "minimal_recovery_file", "evidence_status",
    ]
    output_rows = []
    for row in rows:
        configuration = row["configuration"]
        budget, seed = configuration.removeprefix("N").split("_seed", 1)
        receipt_rel = Path(row["receipt_path"])
        receipt = ROOT / receipt_rel
        payload = json.loads(receipt.read_text(encoding="utf-8"))
        expected = row["checkpoint_sha256"]
        if payload["checkpoint_sha256"] != expected:
            raise RuntimeError(f"receipt checkpoint mismatch: {receipt_rel}")
        config_rel = configuration_path(receipt_rel, row["expert"])
        config = ROOT / config_rel
        config_ok = config.is_file() and sha256(config) == row["config_sha256"]
        if not config_ok:
            raise RuntimeError(f"config hash mismatch or absent: {config_rel}")

        local_rel = Path(row["visible_path"]) if row["visible_path"] else None
        local_ok = bool(
            local_rel
            and (ROOT / local_rel).is_file()
            and sha256(ROOT / local_rel) == expected
        )
        archive_item = archived_by_sha.get(expected)
        archive_path = PROVENANCE_ROOT / archive_item["archive_path"] if archive_item else None
        archive_ok = bool(
            archive_path
            and archive_path.is_file()
            and archive_path.stat().st_size == int(archive_item["bytes"])
            and sha256(archive_path) == expected
        )
        if not local_ok and not archive_ok:
            raise RuntimeError(f"checkpoint absent from canonical and recovered stores: {expected}")
        receipt_parts = receipt_rel.parts
        run_index = receipt_parts.index("runs")
        # Preserve the path below ``.../releases/`` exactly as restored on
        # Jean Zay (release directory plus any budget/seed subdirectories).
        release_rel = Path(*receipt_parts[6:run_index])
        run_tail = Path(*receipt_parts[run_index:]).parent / "model_state.pt"
        remote = RESTORED_ROOT / release_rel / run_tail

        output_rows.append({
            "configuration": configuration,
            "budget": budget,
            "seed": seed,
            "expert": row["expert"],
            "expected_checkpoint_sha256": expected,
            "expected_config_sha256": row["config_sha256"],
            "receipt_path": receipt_rel.as_posix(),
            "config_path": config_rel.as_posix(),
            "config_hash_verified": "TRUE",
            "local_status": "PRESENT_HASH_VERIFIED_CANONICAL" if local_ok else "PRESENT_HASH_VERIFIED_PROVENANCE_ARCHIVE",
            "verified_local_path": (
                local_rel.as_posix() if local_ok
                else archive_path.relative_to(ROOT).as_posix()
            ),
            "local_archive_status": "LFS_OBJECT_PRESENT_HASH_VERIFIED" if local_ok else "RECOVERED_ARCHIVE_HASH_VERIFIED",
            "remote_execution_path_recorded": remote.as_posix(),
            "remote_availability_status": (
                "NOT_REQUIRED_LOCAL_COPY_VERIFIED" if local_ok else
                "LOCAL_PROVENANCE_ARCHIVE_NOW_VERIFIED"
            ),
            "recovery_required": "FALSE",
            "minimal_recovery_file": "",
            "evidence_status": "DIRECTLY_VERIFIED",
        })

    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    counts = {}
    for row in output_rows:
        counts[row["local_status"]] = counts.get(row["local_status"], 0) + 1
    print(json.dumps({"rows": len(output_rows), "local_status": counts}, sort_keys=True))


if __name__ == "__main__":
    main()
