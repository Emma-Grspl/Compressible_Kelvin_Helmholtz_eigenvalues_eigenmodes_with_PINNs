#!/usr/bin/env python3
"""Build final path, model, and SHA256 manifests after repository migration."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "validation/provenance/migration_20261121/MIGRATION_PLAN.csv"
P3_PLAN = ROOT / "validation/provenance/p3_sealed_test_integration_20261121/INTEGRATION_PLAN.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def generated_category(relative: str) -> str:
    first = relative.split("/", 1)[0]
    if first in {"data", "models", "results"}:
        return "SCIENTIFIC_DATA_OR_RESULT"
    if first in {"src", "scripts", "configs"}:
        return "SOURCE_OR_CONFIGURATION"
    if first in {"validation", "reproducibility"}:
        return "VALIDATION_OR_PROVENANCE"
    if first in {"manuscript", "figures", "tables", "assets"}:
        return "PUBLICATION_ARTIFACT"
    return "REPOSITORY_METADATA"


def build_path_map(plan: list[dict[str, str]], p3_plan: list[dict[str, str]]) -> None:
    destination = ROOT / "reproducibility/PATH_MIGRATION_MAP.csv"
    fields = ("old_path", "new_path", "size_bytes", "sha256", "action")
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in plan:
            writer.writerow({
                "old_path": row["current_path"], "new_path": row["destination_path"],
                "size_bytes": row["size_bytes"], "sha256": row["sha256"], "action": row["action"],
            })
        for row in p3_plan:
            writer.writerow({
                "old_path": row["source_path"], "new_path": row["destination_path"],
                "size_bytes": row["size_bytes"], "sha256": row["sha256"],
                "action": "COPY_VERIFIED_SOURCE_REMOVED",
            })


def build_model_registry() -> None:
    registry = []
    p12 = rows(ROOT / "results/uncertainty/jean_zay_final_run/p12_best/P12_BEST_CHECKPOINT_MANIFEST.csv")
    for row in p12:
        if row["project"] == "P1":
            relative = f"models/p1_best/seed_{row['seed']}/model_best.pt"
        else:
            relative = f"models/p2_best/{row['variant']}/seed_{row['seed']}/model_best.pt"
        registry.append({
            "scientific_part": row["project"], "model_role": row["variant"],
            "seed_or_chart": row["seed"], "relative_path": relative,
            "size_bytes": (ROOT / relative).stat().st_size, "sha256": row["checkpoint_sha256"],
            "selection": "FROZEN_BEST_NON_TERMINAL",
        })
    atlas_path = ROOT / (
        "results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/"
        "runs/C50_N720_SPECTRAL_MODAL_FULL_01/atlas/ATLAS.json"
    )
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    for model in atlas["models"]:
        relative = "models/p3_atlas/checkpoints/" + model["checkpoint"]
        registry.append({
            "scientific_part": "P3", "model_role": model["family"],
            "seed_or_chart": model["chart"], "relative_path": relative,
            "size_bytes": (ROOT / relative).stat().st_size, "sha256": model["sha256"],
            "selection": "ATLAS_JSON_CANONICAL_JOINT_MODEL_STATE",
        })
    destination = ROOT / "models/MODEL_REGISTRY.csv"
    fields = ("scientific_part", "model_role", "seed_or_chart", "relative_path", "size_bytes", "sha256", "selection")
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(registry)


def build_file_manifest(plan: list[dict[str, str]], p3_plan: list[dict[str, str]]) -> None:
    by_destination = {row["destination_path"]: row for row in plan}
    p3_destinations = {row["destination_path"] for row in p3_plan}
    destination = ROOT / "reproducibility/FILE_MANIFEST_SHA256.csv"
    fields = ("relative_path", "size_bytes", "sha256", "scientific_category", "source_origin", "freeze_status")
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file() or ".git" in path.parts or path == destination:
                continue
            relative = path.relative_to(ROOT).as_posix()
            planned = by_destination.get(relative)
            is_p3_sealed_reference = relative in p3_destinations
            writer.writerow({
                "relative_path": relative, "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
                "scientific_category": (
                    "P3_SEALED_TEST_REFERENCE" if is_p3_sealed_reference
                    else planned["scientific_category"] if planned else generated_category(relative)
                ),
                "source_origin": (
                    "JEAN_ZAY_P3_SEALED_TEST_TRANSFER_20261121" if is_p3_sealed_reference
                    else planned["source_origin"] if planned else "POST_MIGRATION_GENERATED"
                ),
                "freeze_status": (
                    "FROZEN_SCIENTIFIC_REFERENCE" if is_p3_sealed_reference
                    else planned["freeze_status"] if planned else "MODIFIABLE_REPOSITORY_METADATA"
                ),
            })


def main() -> None:
    plan = rows(PLAN)
    p3_plan = rows(P3_PLAN)
    build_path_map(plan, p3_plan)
    build_model_registry()
    build_file_manifest(plan, p3_plan)
    print("MANIFESTS_BUILT", len(plan), "migration files and", len(p3_plan), "P3 reference files")


if __name__ == "__main__":
    main()
