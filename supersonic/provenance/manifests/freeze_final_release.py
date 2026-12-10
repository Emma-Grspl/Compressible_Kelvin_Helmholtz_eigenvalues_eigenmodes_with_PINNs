#!/usr/bin/env python3
import os
import csv
import json
import hashlib
import tarfile
from pathlib import Path
from collections import Counter

A = Path(os.environ["KH_ARTICLE"]).resolve()
B = Path(os.environ["KH_SHOOT"]).resolve()
W = Path(os.environ["WORK"]).resolve()
S = Path(os.environ["STORE"]).resolve()
H = Path.home().resolve()
OUT = Path(os.environ["KH_RELEASE"])

D = A / "06_MANIFESTS/FINAL_RELEASE_V1"

cache = {}

def req(ok, msg):
    if not ok:
        raise RuntimeError("STOP: " + msg)

def sha(p):
    p = Path(p).resolve()
    if p not in cache:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(4 << 20), b""):
                h.update(chunk)
        cache[p] = h.hexdigest()
    return cache[p]

def load(p):
    return json.loads(Path(p).read_text())

def readcsv(p):
    with Path(p).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def save(p, data):
    with Path(p).open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")

def verify(item):
    p = Path(item["path"])
    req(p.is_file(), f"Missing file {p}")
    req(sha(p) == item["sha256"], f"SHA drift {p}")
    return p

req(not OUT.exists(), "Release already exists on STORE")
req(not D.exists(), "Release manifest already exists")

# ====================================================
# 1. FINAL SCIENTIFIC RESULTS
# ====================================================

direct = load(B / "DIRECT_TIMING_V1/REPORT.json")

modal = load(
    B / "MODAL_RESULTS_FIX1_V1/full/REPORT.json"
)

spectral = load(
    B / "COMPARATIVE_RESULTS/SPECTRAL_FIX1_V1"
    / "SPECTRAL_REPORT.json"
)

analysis = load(
    B / "COMPARATIVE_RESULTS/FINAL_ANALYSIS_V1"
    / "FINAL_ANALYSIS.json"
)

roots = load(B / "ROOT_RESULTS_V1/full/REPORT.json")

ablations = load(
    A / "05_ABLATIONS/ARTICLE_TABLES_V1"
    / "TABLES_SUMMARY.json"
)

req(direct["n"] == 6000, "Direct timing incomplete")
req(modal["n"] == 12000, "Modal campaign incomplete")
req(roots["n_attempts"] == 12000, "Root campaign incomplete")
req(spectral["n_attempts"] == 12000, "Spectral incomplete")

verify(direct["pointwise"])
verify(modal["pointwise"])
verify(roots["all_roots"])
verify(roots["flat_csv"])

req(
    analysis["source_sha256"]
    == modal["pointwise"]["sha256"],
    "Final analysis provenance mismatch"
)

expected_direct = {
    "REFERENCE": 1924,
    "SEED_2345": 1858,
    "SEED_3456": 1877
}

for atlas, n in expected_direct.items():

    r = direct["summaries"][atlas]

    req(r["frozen_joint_pass"] == n, "Direct score drift")
    req(r["modal_status_disagreements"] == 0,
        "Modal reproduction failure")

    req(r["max_modal_metric_difference"] == 0,
        "Modal metric reproduction drift")

expected_shoot = {
    "PINN_SEEDED_REFERENCE": 1944,
    "PINN_SEEDED_SEED_2345": 1952,
    "PINN_SEEDED_SEED_3456": 1958,
    "RANDOM_11939": 1077,
    "RANDOM_24471": 1010,
    "RANDOM_39077": 992
}

for name, n in expected_shoot.items():
    req(
        modal["summaries"][name]["joint_confirmed"] == n,
        "Shooting score drift " + name
    )

req(ablations["extraction_issues"] == 0,
    "Unresolved article table extraction")

print("FINAL_SCIENTIFIC_RESULTS_PASS")

# ====================================================
# 2. CHECKPOINTS AND PIPELINES
# ====================================================

models = load(
    A / "06_MANIFESTS/SELECTED_CHECKPOINTS.json"
)

req(len(models) == 51, "Incorrect checkpoint count")

counts = Counter()
initials = 0

for m in models:

    atlas = m["atlas"]
    parent = m["parent"]

    path = A / m["relative_path"]

    req(sha(path) == m["sha256"],
        f"Checkpoint drift {atlas} {parent}")

    p = (
        A / "02_PIPELINES" / atlas / parent
        / "TRAINING_PIPELINE.json"
    )

    pipeline = load(p)

    req(
        pipeline["checkpoint"]["sha256"] == m["sha256"],
        "Pipeline checkpoint mismatch"
    )

    for field in ("configuration", "trainer"):

        x = pipeline[field]

        req(
            sha(A / x["relative_path"]) == x["sha256"],
            f"Pipeline source drift {atlas} {parent} {field}"
        )

    initial = pipeline.get("initial_checkpoint")

    if initial is not None:

        req(
            sha(A / initial["relative_path"])
            == initial["sha256"],
            "Initial checkpoint drift"
        )

        initials += 1

    counts[atlas] += 1

req(counts == {
    "REFERENCE": 17,
    "SEED_2345": 17,
    "SEED_3456": 17
}, "Atlas coverage drift")

req(initials == 34, "Initial checkpoint count drift")

print("SELECTED_CHECKPOINTS_PASS 51/51")
print("INITIAL_CHECKPOINTS_PASS 34/34")
print("TRAINING_PIPELINES_PASS 51/51")

# ====================================================
# 3. CLASSICAL FIX1 REFERENCES
# ====================================================

refroot = (
    W / "KH_SUP_REF2000_V1/references"
    / "CLASSICAL_REF2000_REBUILD_FIX1_20261205"
)

refcsv = refroot / "REF2000_CLASSICAL_2000.csv"

req(
    sha(refcsv) ==
    "c582927eadcf6c66dac6bcfb4c6476aa18683a656a9ec1578a7ace3f0f65fdcf",
    "Reference SHA drift"
)

refs = readcsv(refcsv)

req(len(refs) == 2000, "Reference count drift")
req(len({r["target_id"] for r in refs}) == 2000,
    "Duplicate reference targets")

external = {}

def retain_external(path, expected=None):

    p = Path(path).resolve()

    req(p.is_file(), f"Missing external file {p}")

    digest = sha(p)

    if expected is not None:
        req(digest == expected, f"External SHA drift {p}")

    if p.is_relative_to(A):
        return

    external[str(p)] = digest

retain_external(refcsv)

for r in refs:

    p = (refroot / r["mode_file"]).resolve()

    req(p.is_relative_to(refroot.resolve()),
        "Reference mode escaped reference root")

    retain_external(p, r["mode_sha256"])

for name in (
    "FINAL_REPORT.json",
    "REF2000_MODES_FULL.csv.gz"
):
    p = refroot / name
    if p.is_file():
        retain_external(p)

print("CLASSICAL_REFERENCE_MODES_PASS 2000/2000")

# ====================================================
# 4. EXPLICITLY PINNED EXTERNAL DEPENDENCIES
#
# Do not assume that this is a complete runtime closure.
# ====================================================

documents = []

for p in (A / "06_MANIFESTS").rglob("*.json"):
    documents.append(p)

for p in (A / "02_PIPELINES").glob(
    "*/*/TRAINING_PIPELINE.json"
):
    documents.append(p)

for p in (B / "MANIFESTS").glob("*.json"):
    documents.append(p)

pinned = {}
local_aliases = {}
issues = []

def walk(obj):

    if isinstance(obj, dict):

        if (
            isinstance(obj.get("path"), str)
            and isinstance(obj.get("sha256"), str)
            and len(obj["sha256"]) == 64
        ):

            path = Path(obj["path"])

            if path.is_absolute():
                pinned.setdefault(
                    str(path), set()
                ).add(obj["sha256"])

        if (
            isinstance(obj.get("original"), str)
            and isinstance(obj.get("relative_path"), str)
            and isinstance(obj.get("sha256"), str)
        ):

            original = obj["original"]
            target = A / obj["relative_path"]

            if target.is_file():

                digest = sha(target)

                if digest == obj["sha256"]:

                    local_aliases[original] = {
                        "path": str(target),
                        "sha256": digest
                    }

                else:
                    issues.append({
                        "issue": "LOCAL_COPY_SHA_DRIFT",
                        "path": str(target)
                    })

        for value in obj.values():
            walk(value)

    elif isinstance(obj, list):

        for value in obj:
            walk(value)

for p in documents:
    walk(load(p))

for name, digests in sorted(pinned.items()):

    if len(digests) != 1:

        issues.append({
            "issue": "CONFLICTING_PINNED_DIGESTS",
            "path": name,
            "digests": sorted(digests)
        })

        continue

    expected = next(iter(digests))

    alias = local_aliases.get(name)

    if alias and alias["sha256"] == expected:
        continue

    p = Path(name)

    if not p.is_file():

        issues.append({
            "issue": "MISSING_PINNED_FILE",
            "path": name,
            "sha256": expected
        })

        continue

    if sha(p) != expected:

        issues.append({
            "issue": "PINNED_FILE_SHA_DRIFT",
            "path": name,
            "sha256": expected
        })

        continue

    retain_external(p, expected)

print("PINNED_PATHS", len(pinned))
print("LOCAL_ALIASES", len(local_aliases))
print("EXTERNAL_FILES", len(external))
print("DEPENDENCY_ISSUES", len(issues))

# ====================================================
# 5. FINAL RELEASE MANIFEST ON WORK
# ====================================================

D.mkdir()

save(D / "SCIENTIFIC_STATUS.json", {
    "selected_checkpoints": 51,
    "initial_checkpoints": 34,
    "reference_targets": 2000,
    "direct_evaluations": 6000,
    "shooting_attempts": 12000,
    "direct_joint": expected_direct,
    "shooting_joint": expected_shoot,
    "uncertified_classical_modes": 38,
    "scientific_results_complete": True,
    "standalone_runtime_certified": False,
    "cleanup_authorized": False
})

save(D / "EXTERNAL_DEPENDENCIES.json", {
    "external_files": external,
    "pinned_paths": {
        k: sorted(v) for k, v in pinned.items()
    },
    "local_aliases": local_aliases,
    "dependency_issues": issues,
    "runtime_closure_certified": False
})

print("WORK_RELEASE_MANIFEST_PASS")

# ====================================================
# 6. BUILD VERIFIED STORE ARCHIVE
# ====================================================

members = []

def archive_name(p):

    for label, root in (
        ("WORK", W),
        ("HOME", H),
        ("STORE", S)
    ):

        if p.is_relative_to(root):
            return (
                "EXTERNAL/" + label + "/"
                + str(p.relative_to(root))
            )

    return "EXTERNAL/ABSOLUTE/" + str(p).lstrip("/")

def add(p, name):

    p = Path(p)

    req(not p.is_symlink(),
        f"Unexpected symbolic link {p}")

    members.append({
        "source": str(p),
        "member": name,
        "size": p.stat().st_size,
        "sha256": sha(p)
    })

for p in sorted(A.rglob("*")):

    if p.is_symlink():
        raise RuntimeError("STOP: Symlink " + str(p))

    if p.is_file():

        add(
            p,
            "ARTICLE/" + str(p.relative_to(A))
        )

for name in sorted(external):

    p = Path(name)
    add(p, archive_name(p))

req(
    len({x["member"] for x in members}) == len(members),
    "Duplicate archive member"
)

print("ARCHIVE_FILES", len(members))
print(
    "ARCHIVE_GIB",
    round(sum(x["size"] for x in members)/2**30, 3)
)

OUT.mkdir()

partial = OUT / "KH_SUP_ARTICLE_FINAL.tar.partial"
final = OUT / "KH_SUP_ARTICLE_FINAL.tar"

with tarfile.open(partial, "x") as tar:

    for item in members:

        tar.add(
            item["source"],
            arcname=item["member"],
            recursive=False
        )

print("ARCHIVE_WRITTEN")

expected = {x["member"]: x for x in members}
seen = set()

with tarfile.open(partial, "r") as tar:

    for member in tar:

        req(member.name in expected,
            "Unexpected archive member")

        req(member.name not in seen,
            "Duplicate archived member")

        item = expected[member.name]

        req(member.isfile(), "Nonregular member")
        req(member.size == item["size"], "Size drift")

        h = hashlib.sha256()

        with tar.extractfile(member) as f:

            for chunk in iter(lambda: f.read(4 << 20), b""):
                h.update(chunk)

        req(
            h.hexdigest() == item["sha256"],
            "Archived member SHA drift " + member.name
        )

        seen.add(member.name)

req(seen == set(expected), "Archive incomplete")

partial.rename(final)

save(OUT / "FILE_MANIFEST.json", members)

with (OUT / "SHA256SUMS.txt").open("x") as f:

    for name in (
        "KH_SUP_ARTICLE_FINAL.tar",
        "FILE_MANIFEST.json"
    ):

        f.write(f"{sha(OUT/name)}  {name}\n")

save(OUT / "RELEASE_STATUS.json", {
    "archive_members_verified": len(seen),
    "archive_sha256": sha(final),
    "scientific_results_complete": True,
    "dependency_issues": len(issues),
    "standalone_runtime_certified": False,
    "cleanup_authorized": False
})

print("ALL_ARCHIVE_MEMBERS_SHA_PASS")
print("WORK", A)
print("STORE", final)
print("FINAL_ARTICLE_RELEASE_PASS")

if issues:
    print("CLEANUP_BLOCKED_BY_DEPENDENCY_ISSUES")
else:
    print("EXPLICIT_DEPENDENCIES_PASS")
    print("RUNTIME_CLOSURE_REVIEW_REQUIRED")

