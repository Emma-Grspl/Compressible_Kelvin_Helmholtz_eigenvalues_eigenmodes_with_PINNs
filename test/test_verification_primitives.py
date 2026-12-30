from __future__ import annotations

import hashlib

import pytest

from scripts.verify.validation_primitives import (
    is_lfs_pointer,
    require_denominator,
    require_mask_alignment,
    require_relative_path,
    require_sha256,
    require_unique,
)


@pytest.mark.metadata
def test_synthetic_valid_records(tmp_path):
    payload = tmp_path / "payload.txt"
    payload.write_text("trusted\n", encoding="utf-8")
    require_relative_path(tmp_path, "payload.txt")
    require_unique(["a", "b"])
    require_sha256(payload, hashlib.sha256(b"trusted\n").hexdigest())
    require_denominator(3, 5)
    require_mask_alignment(2, 2)
    assert not is_lfs_pointer(payload)


@pytest.mark.metadata
@pytest.mark.parametrize("relative", ["../escape.txt", "/tmp/escape.txt"])
def test_synthetic_path_traversal_is_rejected(tmp_path, relative):
    with pytest.raises(ValueError):
        require_relative_path(tmp_path, relative)


@pytest.mark.metadata
def test_synthetic_duplicate_hash_denominator_mask_and_pointer_failures(tmp_path):
    with pytest.raises(ValueError):
        require_unique(["same", "same"])
    payload = tmp_path / "payload.txt"
    payload.write_text("wrong\n", encoding="utf-8")
    with pytest.raises(ValueError):
        require_sha256(payload, hashlib.sha256(b"expected\n").hexdigest())
    with pytest.raises(ValueError):
        require_denominator(6, 5)
    with pytest.raises(ValueError):
        require_mask_alignment(1, 2)
    pointer = tmp_path / "pointer"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:x\nsize 1\n", encoding="utf-8")
    assert is_lfs_pointer(pointer)
