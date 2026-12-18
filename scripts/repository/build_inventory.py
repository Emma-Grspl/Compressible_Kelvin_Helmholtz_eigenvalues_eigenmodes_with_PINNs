#!/usr/bin/env python3
"""Build a fresh SHA-256 inventory and compare it with a relocated baseline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_symlink():
        digest.update(path.readlink().as_posix().encode())
        return digest.hexdigest()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    excluded = {
        "documentation/repository_restructuring/post_restructuring_inventory.csv",
        "documentation/repository_restructuring/post_restructuring_inventory_summary.json",
        "documentation/repository_restructuring/FINAL_REPOSITORY_RESTRUCTURING_REPORT.md",
    }
    for path in sorted(p for p in root.rglob("*") if (p.is_file() or p.is_symlink()) and ".git" not in p.parts):
        relative = path.relative_to(root).as_posix()
        if relative in excluded or path.name == ".DS_Store":
            continue
        rows.append({
            "path": relative,
            "entry_type": "symlink" if path.is_symlink() else "regular_file",
            "size_bytes": str(path.lstat().st_size),
            "sha256": sha256(path),
        })
    return rows


def read_mapping(path: Path) -> dict[str, list[dict[str, str]]]:
    by_old: dict[str, list[dict[str, str]]] = {}
    for row in csv.DictReader(path.open(newline="", encoding="utf-8")):
        by_old.setdefault(row["old_path"], []).append(row)
    return by_old


def compare(
    root: Path,
    baseline_path: Path,
    mapping_path: Path,
    current_hashes: dict[str, str],
) -> dict[str, object]:
    baseline = list(csv.DictReader(baseline_path.open(newline="", encoding="utf-8")))
    mapping = read_mapping(mapping_path)
    missing: list[str] = []
    mismatched: list[str] = []
    unchanged = 0
    relocated = 0
    excluded_os_metadata = 0
    for row in baseline:
        old = row["relative_path"]
        if Path(old).name == ".DS_Store":
            excluded_os_metadata += 1
            continue
        expected = row["sha256"]
        if current_hashes.get(old) == expected:
            unchanged += 1
            continue
        candidates = [m for m in mapping.get(old, []) if m["sha256_before"] == expected]
        found = False
        for candidate in candidates:
            if current_hashes.get(candidate["new_path"]) == expected:
                relocated += 1
                found = True
                break
        if found:
            continue
        if old in current_hashes:
            mismatched.append(old)
        else:
            missing.append(old)
    return {
        "status": "PASS" if not missing and not mismatched else "FAIL",
        "baseline_records": len(baseline),
        "preserved_at_original_path": unchanged,
        "preserved_at_mapped_path": relocated,
        "excluded_os_metadata": excluded_os_metadata,
        "missing_count": len(missing),
        "hash_mismatch_count": len(mismatched),
        "missing": missing,
        "hash_mismatches": mismatched,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--mapping", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    rows = inventory(root)
    args.inventory.parent.mkdir(parents=True, exist_ok=True)
    with args.inventory.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("path", "entry_type", "size_bytes", "sha256"))
        writer.writeheader()
        writer.writerows(rows)
    suffixes = Counter(Path(row["path"]).suffix.lower() or "[none]" for row in rows)
    summary: dict[str, object] = {
        "status": "PASS",
        "record_count": len(rows),
        "total_size_bytes": sum(int(row["size_bytes"]) for row in rows),
        "suffix_counts": dict(sorted(suffixes.items())),
        "scientific_computation_performed": False,
    }
    if args.baseline and args.mapping:
        preservation = compare(
            root,
            args.baseline,
            args.mapping,
            {row["path"]: row["sha256"] for row in rows},
        )
        summary["baseline_preservation"] = preservation
        summary["status"] = preservation["status"]
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
