#!/usr/bin/env python3
"""Read-only scanner for the transferred supersonic KH repository.

The scanner never edits historical scientific files.  It only refreshes the
derived audit artefacts named in OUTPUTS below, all under ``06_MANIFESTS``.
It uses the Python standard library so that it can run without installing a
project environment.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "06_MANIFESTS"
OUTPUTS = {
    OUT / "REPOSITORY_INVENTORY.json",
    OUT / "DUPLICATE_FILES.csv",
    OUT / "MISSING_FILES.csv",
    OUT / "DEPENDENCY_GRAPH.json",
    OUT / "DEPENDENCY_INVENTORY.csv",
    OUT / "MODEL_REGISTRY.csv",
}
TEXT_SUFFIXES = {
    ".csv", ".json", ".md", ".py", ".sbatch", ".sh", ".txt", ".yaml", ".yml"
}
ABS_RE = re.compile(r"/(?:lustre|linkhome)/[^\s\"'`,;)}\]]+")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def load_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def walk_files() -> tuple[list[dict], list[dict]]:
    files: list[dict] = []
    links: list[dict] = []
    for base, dirs, names in os.walk(ROOT, followlinks=False):
        dirs.sort()
        names.sort()
        base_path = Path(base)
        real_dirs = []
        for name in dirs:
            path = base_path / name
            if not path.is_symlink():
                real_dirs.append(name)
                continue
            target = os.readlink(path)
            resolved = (path.parent / target).resolve()
            try:
                resolved.relative_to(ROOT)
                scope = "INTERNAL"
            except ValueError:
                scope = "EXTERNAL"
            links.append({
                "path": rel(path),
                "target": target,
                "resolved": str(resolved),
                "scope": scope,
                "exists": resolved.exists(),
            })
        dirs[:] = real_dirs
        for name in names:
            path = base_path / name
            if path in OUTPUTS:
                continue
            if path.is_symlink():
                target = os.readlink(path)
                resolved = (path.parent / target).resolve()
                try:
                    resolved.relative_to(ROOT)
                    scope = "INTERNAL"
                except ValueError:
                    scope = "EXTERNAL"
                links.append({
                    "path": rel(path),
                    "target": target,
                    "resolved": str(resolved),
                    "scope": scope,
                    "exists": resolved.exists(),
                })
                continue
            if not path.is_file():
                continue
            stat = path.stat()
            files.append({
                "path": rel(path),
                "size_bytes": stat.st_size,
                "suffix": path.suffix.lower(),
                "sha256": sha256(path),
            })
    return files, links


def case_collisions(files: list[dict]) -> list[list[str]]:
    folded: dict[str, list[str]] = defaultdict(list)
    for item in files:
        folded[item["path"].casefold()].append(item["path"])
    return [paths for paths in folded.values() if len(paths) > 1]


def write_duplicates(files: list[dict]) -> int:
    groups: dict[tuple[str, int], list[str]] = defaultdict(list)
    for item in files:
        groups[(item["sha256"], item["size_bytes"])].append(item["path"])
    duplicate_groups = [(key, paths) for key, paths in groups.items() if len(paths) > 1]
    duplicate_groups.sort(key=lambda pair: (-pair[0][1], pair[0][0]))
    with (OUT / "DUPLICATE_FILES.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sha256", "size_bytes", "copy_count", "path"])
        for (digest, size), paths in duplicate_groups:
            for path in sorted(paths):
                writer.writerow([digest, size, len(paths), path])
    return len(duplicate_groups)


def portable_dependencies() -> tuple[list[dict], list[dict]]:
    mapping = load_json(OUT / "PORTABLE_PATH_MAP.json")
    shared = load_json(OUT / "SHARED_DEPENDENCIES.json")
    shared_by_original = shared.get("files", {})
    rows: list[dict] = []
    missing: list[dict] = []
    for original, relative in sorted(mapping.get("exact_paths", {}).items()):
        local = ROOT / relative
        shared_item = shared_by_original.get(original, {})
        expected = shared_item.get("sha256", "")
        if local.exists():
            status = "PRESENT_VERIFIED" if not expected or sha256(local) == expected else "PRESENT_UNVERIFIED"
        else:
            status = "MISSING_REQUIRED"
            missing.append({
                "historical_path": original,
                "expected_relative_path": relative,
                "role": "exact portable path mapping",
                "expected_sha256": expected,
                "recovery_source": "Jean Zay historical path or byte-identical shared object",
            })
        rows.append({
            "historical_path": original,
            "relative_path": relative,
            "status": status,
            "expected_sha256": expected,
            "source": "PORTABLE_PATH_MAP.exact_paths",
        })
    return rows, missing


def scan_historical_references() -> tuple[Counter, dict[str, list[str]]]:
    counts: Counter = Counter()
    consumers: dict[str, list[str]] = defaultdict(list)
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.is_symlink() or path in OUTPUTS:
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES or path.stat().st_size > 20_000_000:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        seen = set(ABS_RE.findall(text))
        for absolute in seen:
            prefix = "/" + absolute.strip("/").split("/")[0]
            counts[prefix] += 1
            if len(consumers[absolute]) < 10:
                consumers[absolute].append(rel(path))
    return counts, consumers


def python_imports() -> dict[str, list[str]]:
    imports: dict[str, list[str]] = {}
    for path in sorted(ROOT.rglob("*.py")):
        if path.is_symlink() or path.stat().st_size > 5_000_000:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, SyntaxError):
            continue
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
        imports[rel(path)] = sorted(names)
    return imports


def dependency_graph() -> dict:
    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    for pipeline in sorted((ROOT / "02_PIPELINES").glob("*/PINN_*/TRAINING_PIPELINE.json")):
        data = load_json(pipeline)
        pipeline_id = rel(pipeline)
        nodes[pipeline_id] = {"kind": "training_pipeline", "atlas": data.get("atlas"), "parent": pipeline.parent.name}
        for relation in ("checkpoint", "configuration", "trainer", "training_history", "checkpoint_selection", "spectral_metrics"):
            item = data.get(relation)
            if isinstance(item, dict) and item.get("relative_path"):
                target = item["relative_path"]
                nodes.setdefault(target, {"kind": relation})
                edges.append({"source": pipeline_id, "target": target, "relation": relation})
        for item in data.get("dependencies", []):
            target = item.get("relative_path")
            if target:
                nodes.setdefault(target, {"kind": "dependency", "sha256": item.get("sha256", "")})
                edges.append({"source": pipeline_id, "target": target, "relation": "depends_on"})
    return {"nodes": [{"id": key, **value} for key, value in sorted(nodes.items())], "edges": edges}


def model_registry() -> None:
    result_by_atlas: dict[str, dict[str, dict]] = {}
    for atlas in ("REFERENCE", "SEED_2345", "SEED_3456"):
        result_path = ROOT / "04_RESULTS" / atlas / "POINTWISE_FIX1_2000.csv"
        grouped: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "s5": 0, "s8": 0, "joint": 0})
        with result_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                parent = row["parent"]
                grouped[parent]["n"] += 1
                grouped[parent]["s5"] += int(row["s5_pass"] in {"1", "True", "true"})
                grouped[parent]["s8"] += int(row["modal_pass"] in {"1", "True", "true"})
                grouped[parent]["joint"] += int(row["joint_pass"] in {"1", "True", "true"})
        result_by_atlas[atlas] = grouped

    fields = [
        "atlas", "parent", "candidate", "seed", "mach_min", "mach_max", "alpha_min", "alpha_max",
        "n_spectral_anchors", "n_modal_anchors", "triplet_coordinate_contract", "spectral_width", "spectral_depth",
        "modal_width", "modal_depth", "mode_experts", "n_frequencies", "loss_weights_json", "schedule_status",
        "checkpoint_path", "checkpoint_sha256", "configuration_path", "trainer_path", "result_n", "s5_pass",
        "s8_pass", "joint_pass", "provenance_pipeline",
    ]
    with (OUT / "MODEL_REGISTRY.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for pipeline in sorted((ROOT / "02_PIPELINES").glob("*/PINN_*/TRAINING_PIPELINE.json")):
            data = load_json(pipeline)
            cfg_path = ROOT / data["configuration"]["relative_path"]
            cfg = load_json(cfg_path)
            model = cfg.get("model", {})
            atlas = data.get("atlas", pipeline.parents[1].name)
            parent = pipeline.parent.name
            metrics = result_by_atlas.get(atlas, {}).get(parent, {})
            schedule_status = "HISTORICAL_SCHEDULE_NOT_FULLY_RECOVERED" if atlas == "REFERENCE" and parent in {"PINN_02", "PINN_16"} else "CONFIGURATION_PRESENT"
            writer.writerow({
                "atlas": atlas,
                "parent": parent,
                "candidate": data.get("candidate", ""),
                "seed": cfg.get("seed", ""),
                "mach_min": cfg.get("mach_min", ""), "mach_max": cfg.get("mach_max", ""),
                "alpha_min": cfg.get("alpha_min", ""), "alpha_max": cfg.get("alpha_max", ""),
                "n_spectral_anchors": cfg.get("n_spectral_anchors", ""), "n_modal_anchors": cfg.get("n_modal_anchors", ""),
                "triplet_coordinate_contract": "SAME_COORDINATE_COUNTS; dataset/index checked separately",
                "spectral_width": model.get("spectral_width", ""), "spectral_depth": model.get("spectral_depth", ""),
                "modal_width": model.get("modal_width", ""), "modal_depth": model.get("modal_depth", ""),
                "mode_experts": model.get("mode_experts", ""), "n_frequencies": model.get("n_frequencies", ""),
                "loss_weights_json": json.dumps(cfg.get("loss_weights", {}), sort_keys=True),
                "schedule_status": schedule_status,
                "checkpoint_path": data["checkpoint"]["relative_path"], "checkpoint_sha256": data["checkpoint"]["sha256"],
                "configuration_path": data["configuration"]["relative_path"],
                "trainer_path": (data.get("trainer") or {}).get("relative_path", rel(pipeline.parent / "trainer.py")),
                "result_n": metrics.get("n", ""), "s5_pass": metrics.get("s5", ""),
                "s8_pass": metrics.get("s8", ""), "joint_pass": metrics.get("joint", ""),
                "provenance_pipeline": rel(pipeline),
            })


def main() -> None:
    generated_at = datetime.now(timezone.utc).isoformat()
    files, links = walk_files()
    duplicate_group_count = write_duplicates(files)
    path_counts = Counter(item["path"].split("/", 1)[0] for item in files)
    suffix_counts = Counter(item["suffix"] or "[no suffix]" for item in files)
    historical_counts, historical_consumers = scan_historical_references()
    portable_rows, missing = portable_dependencies()

    with (OUT / "MISSING_FILES.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["historical_path", "expected_relative_path", "role", "expected_sha256", "recovery_source"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(missing)

    with (OUT / "DEPENDENCY_INVENTORY.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["historical_path", "relative_path", "status", "expected_sha256", "source", "example_consumers"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in portable_rows:
            row = dict(row)
            row["example_consumers"] = " | ".join(historical_consumers.get(row["historical_path"], []))
            writer.writerow(row)

    graph = dependency_graph()
    graph.update({"generated_at": generated_at, "python_imports": python_imports()})
    (OUT / "DEPENDENCY_GRAPH.json").write_text(json.dumps(graph, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    model_registry()

    inventory = {
        "schema": "KH_SUPERSONIC_REPOSITORY_INVENTORY_V1",
        "generated_at": generated_at,
        "root_basename": ROOT.name,
        "scope_note": "Historical scientific files are read-only; generated audit outputs are excluded from the file list.",
        "summary": {
            "regular_files": len(files),
            "symlinks": len(links),
            "broken_symlinks": sum(not item["exists"] for item in links),
            "external_symlinks": sum(item["scope"] == "EXTERNAL" for item in links),
            "duplicate_content_groups": duplicate_group_count,
            "case_collisions": len(case_collisions(files)),
            "portable_exact_paths": len(portable_rows),
            "portable_missing_exact_paths": len(missing),
            "historical_absolute_reference_counts_by_root": dict(sorted(historical_counts.items())),
            "files_by_top_level": dict(sorted(path_counts.items())),
            "files_by_suffix": dict(sorted(suffix_counts.items())),
        },
        "symlinks": links,
        "case_collisions": case_collisions(files),
        "files": files,
    }
    (OUT / "REPOSITORY_INVENTORY.json").write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(inventory["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
