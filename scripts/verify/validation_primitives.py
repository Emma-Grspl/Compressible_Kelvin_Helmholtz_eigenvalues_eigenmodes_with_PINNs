"""Small pure validators used by repository checks and synthetic tests."""

from __future__ import annotations

import hashlib
from pathlib import Path


def require_relative_path(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    root_resolved = root.resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError(f"path escapes repository root: {relative}")
    return candidate


def require_unique(values: list[str]) -> None:
    if len(values) != len(set(values)):
        raise ValueError("duplicate record key")


def require_sha256(path: Path, expected: str) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"hash mismatch for {path}")


def require_denominator(numerator: int, denominator: int) -> None:
    if denominator <= 0 or numerator < 0 or numerator > denominator:
        raise ValueError("invalid numerator/denominator")


def require_mask_alignment(mask_length: int, row_count: int) -> None:
    if mask_length != row_count:
        raise ValueError("selection mask length does not match rows")


def is_lfs_pointer(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(48).startswith(b"version https://git-lfs.github.com/spec/v1")
