#!/usr/bin/env python3
"""Validate the generated claim-to-evidence CSV/JSON pair without scientific execution."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "documentation/publication/CLAIM_EVIDENCE_REGISTER.csv"
JSON_PATH = ROOT / "documentation/publication/CLAIM_EVIDENCE_REGISTER.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as f:
        csv_rows = list(csv.DictReader(f))
    payload = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    json_rows = payload["rows"]
    if payload["fields"] != list(csv_rows[0]):
        raise SystemExit("field-order mismatch")
    if len(csv_rows) != payload["row_count"] or csv_rows != json_rows:
        raise SystemExit("CSV/JSON mismatch")
    ids = [row["claim_id"] for row in csv_rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate claim_id")
    checked = 0
    paths: set[str] = set()
    for row in csv_rows:
        for path_field, hash_field in (
            ("source_path", "source_sha256"),
            ("scoring_script", "scoring_sha256"),
            ("output_path", "output_sha256"),
        ):
            rel = row[path_field]
            if not rel:
                continue
            path = ROOT / rel
            if not path.is_file() or not row[hash_field]:
                raise SystemExit(f"missing referenced file or hash: {row['claim_id']}:{rel}")
            if digest(path) != row[hash_field]:
                raise SystemExit(f"hash mismatch: {row['claim_id']}:{rel}")
            checked += 1
            paths.add(rel)
    print(json.dumps({
        "rows": len(csv_rows),
        "unique_claim_ids": len(set(ids)),
        "hashed_path_associations": checked,
        "distinct_referenced_files": len(paths),
        "status": "PASS",
    }, indent=2))


if __name__ == "__main__":
    main()
