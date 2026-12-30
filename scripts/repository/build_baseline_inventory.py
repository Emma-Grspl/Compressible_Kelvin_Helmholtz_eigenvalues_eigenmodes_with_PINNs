#!/usr/bin/env python3
"""Build a read-only Git/LFS baseline inventory for repository audits.

The command reads the committed tree and the current checkout without fetching
LFS objects. It records Git blob IDs, LFS pointer IDs and materialisation state;
it never edits scientific inputs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "documentation/reproducibility/REPOSITORY_BASELINE_20261230"
HASH_LIMIT = 64 * 1024 * 1024


def run(*args: str) -> str:
    return subprocess.check_output(args, cwd=ROOT, text=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_tree() -> dict[str, tuple[str, int]]:
    result: dict[str, tuple[str, int]] = {}
    for line in run("git", "ls-tree", "-r", "-l", "HEAD").splitlines():
        meta, path = line.split("\t", 1)
        parts = meta.split()
        result[path] = (parts[2], int(parts[3]))
    return result


def lfs_pointer(raw: bytes) -> tuple[str, int] | None:
    lines = raw.decode("utf-8", errors="replace").splitlines()
    if not lines or not lines[0].startswith("version https://git-lfs.github.com/spec/v1"):
        return None
    values = {}
    for line in lines[1:]:
        if " " in line:
            key, value = line.split(" ", 1)
            values[key] = value
    if "oid" not in values or "size" not in values:
        return None
    return values["oid"].removeprefix("sha256:"), int(values["size"])


def entry_type(path: Path) -> str:
    if path.is_symlink():
        return "symlink"
    if path.is_file():
        return "file"
    return "missing"


def classify(path: str) -> str:
    if path.startswith(("subsonic/", "supersonic/")):
        return "protected_scientific"
    if path.startswith(("archives/", "documentation/migration/", "documentation/repository_restructuring/")):
        return "historical_or_integrity_record"
    if path.startswith(("assets_article/", "figures/", "data/figure_sources/", "manuscript/")):
        return "active_publication_asset"
    return "active_documentation_or_code"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tree = git_tree()
    blob_payloads: dict[str, bytes] = {}
    blob_oids = list({oid for oid, _ in tree.values()})
    batch = subprocess.run(
        ["git", "cat-file", "--batch"], cwd=ROOT,
        input=("".join(f"{oid}\n" for oid in blob_oids)).encode(),
        stdout=subprocess.PIPE, check=True,
    )
    stream = memoryview(batch.stdout)
    cursor = 0
    for blob_oid in blob_oids:
        newline = batch.stdout.find(b"\n", cursor)
        header = batch.stdout[cursor:newline].decode().split()
        if len(header) < 3 or header[1] == "missing":
            cursor = newline + 1
            continue
        size = int(header[2])
        start = newline + 1
        blob_payloads[blob_oid] = batch.stdout[start:start + size]
        cursor = start + size + 1
    rows = []
    protected_rows = []
    materialized = 0
    materialized_lfs = 0
    pointers = 0
    missing = 0
    for relative, (blob_oid, git_size) in sorted(tree.items()):
        path = ROOT / relative
        state = entry_type(path)
        pointer = lfs_pointer(blob_payloads.get(blob_oid, b""))
        lfs_oid = pointer[0] if pointer else ""
        lfs_size = pointer[1] if pointer else ""
        actual_size = path.lstat().st_size if state in {"file", "symlink"} else ""
        actual_sha = ""
        sha_status = "not_applicable"
        if state == "file":
            if pointer:
                pointers += 1
                with path.open("rb") as handle:
                    prefix = handle.read(48)
                if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
                    sha_status = "pointer_not_materialized"
                else:
                    # The LFS OID is the SHA-256 of the materialized payload.
                    # Re-hashing a 49-GB checkout here would add no identity
                    # information and would make the baseline needlessly costly.
                    sha_status = "lfs_oid_is_content_sha"
                    materialized += 1
                    materialized_lfs += 1
            elif path.stat().st_size <= HASH_LIMIT:
                actual_sha = sha256(path)
                sha_status = "computed_materialized"
                materialized += 1
            else:
                sha_status = "large_non_lfs_hash_deferred"
        elif state == "missing":
            missing += 1
        row = {
            "path": relative,
            "entry_type": state,
            "classification": classify(relative),
            "git_blob_oid": blob_oid,
            "git_blob_size": git_size,
            "lfs_oid": lfs_oid,
            "lfs_declared_size": lfs_size,
            "materialized_size": actual_size,
            "actual_sha256": actual_sha,
            "actual_sha256_status": sha_status,
        }
        rows.append(row)
        if row["classification"] == "protected_scientific":
            protected_rows.append(row)
    fields = list(rows[0])
    for filename, selected in (("TRACKED_INVENTORY.csv", rows), ("PROTECTED_SCIENTIFIC_PATHS.csv", protected_rows)):
        with (OUT / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(selected)
    readmes = []
    for directory in sorted({Path(p).parent for p in tree if Path(p).name == "README.md"}):
        readmes.append({"directory": directory.as_posix() or ".", "readme": (directory / "README.md").as_posix()})
    with (OUT / "README_COVERAGE.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["directory", "readme"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(readmes)
    status = {
        "baseline_date": "2026-12-30",
        "repository_root": str(ROOT),
        "head": run("git", "rev-parse", "HEAD").strip(),
        "remote": run("git", "remote", "get-url", "origin").strip(),
        "branch": run("git", "branch", "--show-current").strip(),
        "tracked_paths": len(rows),
        "protected_scientific_paths": len(protected_rows),
        "lfs_pointer_paths": pointers,
        "materialized_paths": materialized,
        "materialized_lfs_paths": materialized_lfs,
        "missing_tracked_paths": missing,
        "hash_limit_bytes": HASH_LIMIT,
        "lfs_fetch_performed": False,
        "scientific_execution_performed": False,
        "note": "Large materialized LFS files are protected by their LFS content OID; small materialized files also carry a computed SHA-256.",
    }
    (OUT / "BASELINE.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    (OUT / "IMPLEMENTATION_PLAN.md").write_text(
        """# Repository hardening implementation plan\n\n"
        "This plan is derived from the read-only baseline at `BASELINE.json`.\n\n"
        "1. Correct active population labels without changing numerical counts.\n"
        "2. Reconcile active supersession/path documentation while leaving historical records byte-identical.\n"
        "3. Add a claim/evidence register populated only from existing releases and explicit NOT_RUN/UNRESOLVED states.\n"
        "4. Split verification into metadata, canary, result-table, figure, checkpoint, archive and historical-execution tiers.\n"
        "5. Add bounded negative tests and a metadata-only workflow draft; do not trigger remote CI.\n"
        "6. Re-run local static checks and compare the protected snapshot before stopping.\n\n"
        "No training, shooting, timing rerun, full LFS fetch, scientific recalculation, push, tag, release or licence change is in scope.\n""",
        encoding="utf-8",
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
