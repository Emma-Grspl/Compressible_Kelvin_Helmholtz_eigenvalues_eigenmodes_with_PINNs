#!/usr/bin/env python3
"""Compare mapped P0 and P3 sealed modal profiles without requiring NumPy."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import struct
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterator


ROOT = Path(__file__).resolve().parents[2]
P0 = ROOT / "data/classical/test/SEALED_TEST_2000"
P3 = ROOT / "data/p3/sealed_test2000_v1/labels"
OUT = ROOT / "validation/scientific/p0_p3_reference_comparison"
COMMON_FIELDS = ("p", "q", "rho", "u", "v", "y")
P3_EXTRA_FIELDS = ("Mach", "alpha", "ci", "eta", "test_id")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def npy_parts(payload: bytes) -> tuple[dict[str, object], bytes]:
    if payload[:6] != b"\x93NUMPY":
        raise ValueError("not an NPY member")
    major = payload[6]
    if major == 1:
        header_length = struct.unpack("<H", payload[8:10])[0]
        start = 10
    elif major in (2, 3):
        header_length = struct.unpack("<I", payload[8:12])[0]
        start = 12
    else:
        raise ValueError(f"unsupported NPY version {major}")
    header = ast.literal_eval(payload[start:start + header_length].decode("latin1"))
    return header, payload[start + header_length:]


def numeric_values(header: dict[str, object], data: bytes) -> Iterator[complex | float | int]:
    descr = str(header["descr"])
    byteorder = descr[0] if descr[0] in "<>=" else "="
    kind = descr[-2:] if descr.endswith("16") else descr[-1:]
    if descr.endswith("c16"):
        fmt = ("<" if byteorder in "<= " else ">") + "dd"
        for real, imag in struct.iter_unpack(fmt, data):
            yield complex(real, imag)
    elif descr.endswith("f8"):
        fmt = ("<" if byteorder in "<= " else ">") + "d"
        for (value,) in struct.iter_unpack(fmt, data):
            yield value
    elif descr.endswith("f4"):
        fmt = ("<" if byteorder in "<= " else ">") + "f"
        for (value,) in struct.iter_unpack(fmt, data):
            yield value
    elif kind in {"1", "2", "4", "8"} and any(token in descr for token in ("i", "u")):
        signed = "i" in descr
        size = int(kind)
        for index in range(0, len(data), size):
            yield int.from_bytes(data[index:index + size], "little" if byteorder in "<= " else "big", signed=signed)
    else:
        raise ValueError(f"unsupported numeric dtype {descr}")


def compare_members(p0_payload: bytes, p3_payload: bytes) -> dict[str, object]:
    p0_header, p0_data = npy_parts(p0_payload)
    p3_header, p3_data = npy_parts(p3_payload)
    base = {
        "p0_dtype": p0_header["descr"], "p3_dtype": p3_header["descr"],
        "p0_shape": repr(p0_header["shape"]), "p3_shape": repr(p3_header["shape"]),
        "exact_npy_member_bytes": p0_payload == p3_payload,
        "numeric_equal": False, "max_abs_difference": "", "classification": "",
    }
    if p0_payload == p3_payload:
        base.update(numeric_equal=True, max_abs_difference="0.0", classification="EXACT_REPRESENTATION_EQUALITY")
        return base
    if p0_header["shape"] != p3_header["shape"]:
        base["classification"] = "PHYSICAL_DIFFERENCE_SHAPE"
        return base
    try:
        max_difference = 0.0
        equal = True
        left = numeric_values(p0_header, p0_data)
        right = numeric_values(p3_header, p3_data)
        for a, b in zip(left, right, strict=True):
            if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
                continue
            equal = False
            max_difference = max(max_difference, abs(a - b))
        base["numeric_equal"] = equal
        base["max_abs_difference"] = repr(max_difference)
        base["classification"] = "NUMERIC_REPRESENTATION_DIFFERENCE" if equal else "PHYSICAL_VALUE_DIFFERENCE"
    except (ValueError, struct.error) as exc:
        base["classification"] = "UNRESOLVED_REPRESENTATION_DIFFERENCE"
        base["max_abs_difference"] = f"ERROR:{exc}"
    return base


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    details = []
    mapping_failures = []
    schema_counts: Counter[str] = Counter()
    for metadata_path in sorted(P3.glob("T2000_*.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        test_id = metadata["test_id"]
        adapter = metadata.get("adapter", {})
        p0_path = P0 / adapter.get("source_npz", "")
        p3_path = P3 / f"{test_id}.npz"
        evidence = []
        if metadata_path.stem == test_id:
            evidence.append("P3_JSON_TEST_ID")
        if p0_path.name.endswith(f"_{test_id}.npz"):
            evidence.append("ADAPTER_SOURCE_FILENAME")
        if p0_path.is_file() and sha256(p0_path) == adapter.get("source_npz_sha256"):
            evidence.append("ADAPTER_SOURCE_SHA256")
        if len(evidence) != 3 or not p3_path.is_file():
            mapping_failures.append({"test_id": test_id, "p0": str(p0_path), "p3": str(p3_path), "evidence": evidence})
            continue
        with zipfile.ZipFile(p0_path) as p0_archive, zipfile.ZipFile(p3_path) as p3_archive:
            p0_fields = {name[:-4] for name in p0_archive.namelist() if name.endswith(".npy")}
            p3_fields = {name[:-4] for name in p3_archive.namelist() if name.endswith(".npy")}
            schema_counts["P0:" + "|".join(sorted(p0_fields))] += 1
            schema_counts["P3:" + "|".join(sorted(p3_fields))] += 1
            if p0_fields != set(COMMON_FIELDS) or p3_fields != set(COMMON_FIELDS + P3_EXTRA_FIELDS):
                mapping_failures.append({"test_id": test_id, "problem": "SCHEMA_MISMATCH", "p0_fields": sorted(p0_fields), "p3_fields": sorted(p3_fields)})
                continue
            for field in COMMON_FIELDS:
                result = compare_members(p0_archive.read(field + ".npy"), p3_archive.read(field + ".npy"))
                details.append({
                    "test_id": test_id,
                    "p0_npz": p0_path.relative_to(ROOT).as_posix(),
                    "p3_npz": p3_path.relative_to(ROOT).as_posix(),
                    "mapping_evidence": ";".join(evidence),
                    "field": field,
                    **result,
                })
    detail_path = OUT / "P0_P3_COMMON_FIELDS_12000.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=details[0].keys())
        writer.writeheader()
        writer.writerows(details)
    classifications = Counter(row["classification"] for row in details)
    fields = {field: Counter(row["classification"] for row in details if row["field"] == field) for field in COMMON_FIELDS}
    status = "PASS" if len(details) == 12000 and classifications == {"EXACT_REPRESENTATION_EQUALITY": 12000} and not mapping_failures else "FAIL"
    report = {
        "scope": "Six common arrays compared after point mapping established by each P3 JSON adapter source filename and SHA256",
        "p0_profiles": len(list(P0.glob("*.npz"))),
        "p3_profiles": len(list(P3.glob("*.npz"))),
        "mapped_points": len({row["test_id"] for row in details}),
        "field_comparisons": len(details),
        "schemas": dict(schema_counts),
        "classification_counts": dict(classifications),
        "per_field": {field: dict(counts) for field, counts in fields.items()},
        "mapping_failures": mapping_failures[:100],
        "interpretation": (
            "Exact NPY member equality proves that the six common arrays are byte-for-byte identical for every explicitly mapped point. "
            "The datasets remain non-interchangeable by default because P3 adds Mach, alpha, ci, eta, and test_id and has a distinct sealed-evaluation role."
        ),
        "status": status,
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(status != "PASS")


if __name__ == "__main__":
    main()
