#!/usr/bin/env python3
import os
import csv
import json
import hashlib
import tarfile
import shutil
import argparse

from pathlib import Path
from collections import Counter

W = Path(os.environ["WORK"]).resolve()
S = Path(os.environ["STORE"]).resolve()
A = Path(os.environ["KH_ARTICLE"]).resolve()
R = Path(os.environ["KH_RELEASE"]).resolve()
C = A / "06_MANIFESTS/CLEANUP_V1"

F = A / "06_MANIFESTS/FINAL_RELEASE_V1"

QW = W / ".KH_SUP_CLEANUP_QUARANTINE_V1"
QS = S / ".KH_SUP_CLEANUP_QUARANTINE_V1"

PLAN = C / "CLEANUP_PLAN.json"

def req(ok, msg):
    if not ok:
        raise RuntimeError("STOP: " + msg)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def load(p):
    return json.loads(Path(p).read_text())

def save(p, data):
    with Path(p).open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")

def readcsv(p):
    with Path(p).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def verify_release():

    status = load(R / "RELEASE_STATUS.json")

    req(status["scientific_results_complete"],
        "Scientific freeze incomplete")

    req(status["dependency_issues"] == 0,
        "Unresolved release dependencies")

    archive = R / "KH_SUP_ARTICLE_FINAL.tar"

    req(
        sha(archive) == status["archive_sha256"],
        "Final archive SHA drift"
    )

    for line in (R / "SHA256SUMS.txt").read_text().splitlines():

        digest, name = line.split(maxsplit=1)

        req(
            sha(R / name.strip()) == digest,
            "Release checksum mismatch " + name
        )

    print("FINAL_STORE_ARCHIVE_PASS", flush=True)

def anchor_dependencies():

    protected = set()
    records = {}

    def retain(path):

        p = Path(path).resolve()

        req(p.is_file(), f"Missing TRAIN dependency {p}")

        protected.add(p)

        if str(p) not in records:

            records[str(p)] = {
                "path": str(p),
                "sha256": sha(p),
                "size": p.stat().st_size
            }

    for atlas in ("REFERENCE", "SEED_2345", "SEED_3456"):

        for i in range(1, 18):

            parent = f"PINN_{i:02d}"

            cfgpath = (
                A / "02_PIPELINES" / atlas / parent
                / "resolved_config.json"
            )

            cfg = load(cfgpath)

            dataset = Path(cfg["dataset_file"])
            index = Path(cfg["modal_reference_index"])

            req(dataset.is_absolute(),
                "Nonabsolute dataset path")

            req(index.is_absolute(),
                "Nonabsolute modal index path")

            retain(dataset)
            retain(index)

            data = readcsv(dataset)
            modes = readcsv(index)

            def key(row):
                return (
                    round(float(row["Mach"]), 9),
                    round(float(row["alpha"]), 9)
                )

            train = [
                r for r in data
                if r["mach_split"] == "train"
                and str(
                    r["usable_as_training_anchor"]
                ).lower() in ("true", "1", "yes", "y")
            ]

            n = len(train)

            req(
                n == int(cfg["n_spectral_anchors"])
                == int(cfg["n_modal_anchors"]),
                "Training anchor count drift "
                + atlas + " " + parent
            )

            ix = {key(r): r for r in modes}

            req(len(ix) == len(modes),
                "Duplicate modal index coordinates")

            req(len({key(r) for r in train}) == n,
                "Duplicate training coordinates")

            for row in train:

                k = key(row)

                req(k in ix, f"Missing TRAIN mode {k}")

                p = Path(ix[k]["mode_npz"])

                req(p.is_absolute(),
                    f"Nonabsolute mode path {p}")

                retain(p)

            # Conservatively keep other existing mode
            # entries referenced by the active index.
            for row in modes:

                p = Path(row["mode_npz"])

                if p.is_absolute() and p.is_file():
                    retain(p)

            print(
                "TRAIN_INPUTS_PASS",
                atlas, parent, "ANCHORS", n,
                flush=True
            )

    return protected, records

def supplement(records, members):

    covered = {
        x["sha256"] for x in members
    }

    missing = [
        r for r in records.values()
        if r["sha256"] not in covered
    ]

    path = R / "TRAIN_INPUTS_SUPPLEMENT.tar"
    tmp = path.with_suffix(".tar.partial")

    req(not path.exists() and not tmp.exists(),
        "TRAIN supplement already exists")

    entries = []

    for r in missing:

        p = Path(r["path"])

        for label, base in (
            ("WORK", W),
            ("STORE", S),
            ("HOME", Path.home().resolve())
        ):

            if p.is_relative_to(base):
                name = label + "/" + str(
                    p.relative_to(base)
                )
                break

        else:
            raise RuntimeError(
                "Unexpected external TRAIN path " + str(p)
            )

        entries.append({
            **r,
            "member": name
        })

    with tarfile.open(tmp, "x") as tar:

        for r in entries:

            tar.add(
                r["path"],
                arcname=r["member"],
                recursive=False
            )

    with tarfile.open(tmp, "r") as tar:

        req(
            len(tar.getmembers()) == len(entries),
            "Supplement member count mismatch"
        )

        for r in entries:

            member = tar.getmember(r["member"])

            req(member.isfile(),
                "Invalid supplement member")

            h = hashlib.sha256()

            with tar.extractfile(member) as f:

                for chunk in iter(
                    lambda: f.read(4 << 20), b""
                ):
                    h.update(chunk)

            req(h.hexdigest() == r["sha256"],
                "TRAIN supplement SHA mismatch")

    tmp.rename(path)

    save(R / "TRAIN_INPUTS_SUPPLEMENT_MANIFEST.json", {
        "archive_sha256": sha(path),
        "n_files": len(entries),
        "files": entries
    })

    print("ADDITIONAL_TRAIN_FILES_ARCHIVED", len(entries))
    print("TRAIN_SUPPLEMENT_PASS")

def prepare():

    req(not PLAN.exists(), "Cleanup plan already exists")
    req(not QW.exists(), "WORK quarantine already exists")
    req(not QS.exists(), "STORE quarantine already exists")

    verify_release()

    deps = load(F / "EXTERNAL_DEPENDENCIES.json")
    members = load(R / "FILE_MANIFEST.json")

    archive_by_member = {
        r["member"]: r["sha256"]
        for r in members
    }

    protected, training = anchor_dependencies()

    supplement(training, members)

    save(C / "TRAIN_INPUTS.json", training)

    # Keep explicit WORK dependencies at original paths.
    # STORE historical aliases may be removed only if
    # their exact content is in the final ARTICLE archive.
    for name in set(
        list(deps["external_files"])
        + list(deps["pinned_paths"])
        + list(deps["local_aliases"])
    ):

        p = Path(name).resolve()

        if p.is_relative_to(S):

            alias = deps["local_aliases"].get(name)

            if alias:

                local = Path(alias["path"]).resolve()

                if local.is_relative_to(A):

                    member = (
                        "ARTICLE/"
                        + str(local.relative_to(A))
                    )

                    if (
                        archive_by_member.get(member)
                        == alias["sha256"]
                        and sha(local) == alias["sha256"]
                    ):
                        continue

        protected.add(p)

    protected.update((A, R))

    # Never remove any parent of a protected file.
    ancestors = set()

    for p in protected:
        ancestors.add(p)
        ancestors.update(p.parents)

    inventory = readcsv(F / "CLEANUP_INVENTORY.csv")

    candidates = []
    chosen = set()

    def covered(p):
        return any(
            x == p or x in p.parents
            for x in chosen
        )

    def add(p, reason):

        p = Path(p)

        req(not p.is_symlink(),
            "Unexpected symlink " + str(p))

        p = p.resolve()

        req(
            p.is_relative_to(W)
            or p.is_relative_to(S),
            "Candidate outside WORK/STORE"
        )

        req(p not in (W, S, A, R),
            "Protected root selected")

        req(
            not p.is_relative_to(A)
            and not p.is_relative_to(R),
            "Publication file selected"
        )

        if p in ancestors or covered(p):
            return

        if p.is_relative_to(W):
            base, qroot, area = W, QW, "WORK"
        else:
            base, qroot, area = S, QS, "STORE"

        chosen.add(p)

        candidates.append({
            "source": str(p),
            "quarantine": str(
                qroot / p.relative_to(base)
            ),
            "area": area,
            "reason": reason,
            "kind": "directory" if p.is_dir() else "file"
        })

    # First: obsolete campaign directories.
    for row in sorted(
        inventory,
        key=lambda r: len(Path(r["path"]).parts)
    ):

        p = Path(row["path"])

        if not p.is_dir():
            continue

        if row["decision"] == (
            "CLEANUP_CANDIDATE_REVIEW_REQUIRED"
        ):

            add(p, "OBSOLETE_CAMPAIGN")

        elif (
            row["area"] == "STORE"
            and p.name ==
            "KH_SUP_CHECKPOINTS_CENTRAL_20261207_V1"
        ):

            add(p, "SUPERSEDED_CHECKPOINT_VAULT")

    # Second: obsolete training artifacts inside
    # historical campaigns that must partially remain.
    for row in inventory:

        if row["area"] != "WORK":
            continue

        root = Path(row["path"]).resolve()

        if root == A or covered(root):
            continue

        for dirname, dirs, names in os.walk(
            root, followlinks=False
        ):

            folder = Path(dirname)

            dirs[:] = [
                d for d in dirs
                if not (folder/d).is_symlink()
                and not covered(folder/d)
            ]

            if covered(folder):
                dirs[:] = []
                continue

            for d in list(dirs):

                p = folder / d

                if folder.name in (
                    "runs", "pilot_runs", "pilots"
                ) and p not in ancestors:

                    add(p, "OBSOLETE_TRAINING_RUN")

                    if covered(p):
                        dirs.remove(d)

            for name in names:

                p = folder / name

                if p.is_symlink():
                    continue

                if p.suffix.lower() in (
                    ".pt", ".pth", ".ckpt"
                ):

                    add(p, "UNSELECTED_CHECKPOINT")

    req(bool(candidates), "No cleanup candidates")

    save(PLAN, {
        "candidates": candidates,
        "protected_paths": sorted(
            str(p) for p in protected
        ),
        "n_training_dependencies": len(training),
        "release_sha256":
            load(R / "RELEASE_STATUS.json")
            ["archive_sha256"]
    })

    print("\n========== CLEANUP PLAN ==========")

    for k, n in Counter(
        (x["area"], x["reason"])
        for x in candidates
    ).items():

        print(k, n)

    print("CLEANUP_PLAN_PASS")
    print("CANDIDATES", len(candidates))
    print("NO_FILES_DELETED")

def restore():

    plan = load(PLAN)

    for r in reversed(plan["candidates"]):

        src = Path(r["source"])
        dst = Path(r["quarantine"])

        if not dst.exists():
            continue

        req(not src.exists(),
            "Restore collision " + str(src))

        src.parent.mkdir(parents=True, exist_ok=True)

        dst.rename(src)

    print("QUARANTINE_RESTORED")

def stage():

    verify_release()

    plan = load(PLAN)

    req(not QW.exists() and not QS.exists(),
        "Existing quarantine")

    try:

        for r in plan["candidates"]:

            src = Path(r["source"])
            dst = Path(r["quarantine"])

            req(src.exists(), "Missing candidate " + str(src))
            req(not dst.exists(), "Quarantine collision")

            dst.parent.mkdir(parents=True, exist_ok=True)

            src.rename(dst)

        # Verify the retained TRAIN files again.
        for r in load(C / "TRAIN_INPUTS.json").values():

            req(
                sha(r["path"]) == r["sha256"],
                "Retained TRAIN dependency drift"
            )

    except Exception:

        restore()
        raise

    print("QUARANTINE_STAGE_PASS")
    print("NO_FILES_PERMANENTLY_DELETED")

def commit():

    verify_release()

    plan = load(PLAN)

    supp = load(
        R / "TRAIN_INPUTS_SUPPLEMENT_MANIFEST.json"
    )

    req(
        sha(R / "TRAIN_INPUTS_SUPPLEMENT.tar")
        == supp["archive_sha256"],
        "TRAIN supplement drift"
    )

    # Require smoke checks from all 51 actual models.
    for i in range(51):

        p = C / "SMOKE" / f"TASK_{i:03d}"

        cert = load(p / "COMPLETE.json")

        req(cert["index"] == i, "Smoke identity drift")
        req(cert["n"] == 1, "Invalid smoke count")

        pointwise = Path(cert["pointwise"]["path"])

        req(
            sha(pointwise) ==
            cert["pointwise"]["sha256"],
            "Smoke output SHA drift"
        )

        rows = readcsv(pointwise)

        req(len(rows) == 1, "Incomplete smoke")

        req(
            rows[0]["modal_status_agrees"] == "1",
            "Modal disagreement after quarantine"
        )

        req(
            float(rows[0]["modal_metric_max_difference"])
            <= 1e-10,
            "Modal metric drift after quarantine"
        )

    req(
        (C / "SHOOTING_RUNTIME_PASS.txt").is_file(),
        "Historical shooting runtime not validated"
    )

    for r in load(C / "TRAIN_INPUTS.json").values():

        req(
            sha(r["path"]) == r["sha256"],
            "TRAIN dependency missing or modified"
        )

    for r in plan["candidates"]:

        req(
            Path(r["quarantine"]).exists(),
            "Quarantine incomplete"
        )

        req(
            not Path(r["source"]).exists(),
            "Original candidate unexpectedly recreated"
        )

    save(C / "CLEANUP_AUTHORIZATION.json", {
        "final_release_verified": True,
        "training_inputs_verified": True,
        "model_smokes_pass": 51,
        "shooting_runtime_import_pass": True,
        "standalone_training_replay_certified": False
    })

    # Only the two exact quarantine directories
    # belonging to this cleanup can be destroyed.
    for q in (QW, QS):

        if q.exists():

            req(not q.is_symlink(),
                "Quarantine is a symlink")

            shutil.rmtree(q)

            print("QUARANTINE_DELETED", q)

    save(C / "CLEANUP_COMPLETE.json", {
        "deleted_entries": len(plan["candidates"]),
        "final_article_preserved": str(A),
        "final_store_release_preserved": str(R)
    })

    print("CLEANUP_COMPLETE")
    print("FINAL_PUBLICATION_PRESERVED")

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        required=True,
        choices=("prepare", "stage", "restore", "commit")
    )

    args = parser.parse_args()

    {
        "prepare": prepare,
        "stage": stage,
        "restore": restore,
        "commit": commit
    }[args.stage]()
