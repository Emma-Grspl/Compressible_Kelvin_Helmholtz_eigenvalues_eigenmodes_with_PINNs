#!/usr/bin/env python3
"""Refresh only the working repository SHA256 manifest."""

from build_repository_manifests import PLAN, P3_PLAN, build_file_manifest, rows


def main() -> None:
    build_file_manifest(rows(PLAN), rows(P3_PLAN))
    print("FILE_MANIFEST_SHA256_REFRESHED")


if __name__ == "__main__":
    main()
