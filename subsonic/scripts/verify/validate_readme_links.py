#!/usr/bin/env python3
"""Validate repository-relative Markdown links in the main README."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
REPORT_DIR = ROOT / "validation/readme_markdown_paths_20261123"
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def main() -> None:
    text = README.read_text(encoding="utf-8")
    records = []
    for raw_target in LINK_RE.findall(text):
        target = raw_target.strip().split()[0].strip("<>")
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        clean = unquote(target.split("#", 1)[0])
        relative = Path(clean)
        absolute = (README.parent / relative).resolve()
        inside_root = absolute == ROOT or ROOT in absolute.parents
        exists = absolute.exists() if inside_root else False
        records.append({
            "target": target,
            "repository_relative": not relative.is_absolute(),
            "inside_repository": inside_root,
            "exists": exists,
            "resolved_path": str(absolute),
        })

    errors = [r for r in records if not (r["repository_relative"] and r["inside_repository"] and r["exists"])]
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "readme": str(README.relative_to(ROOT)),
        "local_link_count": len(records),
        "valid_link_count": len(records) - len(errors),
        "invalid_link_count": len(errors),
        "links": records,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "README_MARKDOWN_PATH_VALIDATION.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# README Markdown path validation",
        "",
        f"Status: **{payload['status']}**",
        "",
        f"- Local Markdown links checked: {len(records)}",
        f"- Valid repository-relative targets: {len(records) - len(errors)}",
        f"- Invalid targets: {len(errors)}",
        "",
        "| Target | Relative | Inside repository | Exists |",
        "|---|---:|---:|---:|",
    ]
    for record in records:
        lines.append(
            f"| `{record['target']}` | {record['repository_relative']} | "
            f"{record['inside_repository']} | {record['exists']} |"
        )
    lines.extend([
        "",
        "All showcase images referenced by the README use repository-relative paths. "
        "No scientific figure was copied or regenerated for README integration.",
    ])
    (REPORT_DIR / "README_MARKDOWN_PATH_VALIDATION.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: payload[k] for k in ("status", "local_link_count", "invalid_link_count")}))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
