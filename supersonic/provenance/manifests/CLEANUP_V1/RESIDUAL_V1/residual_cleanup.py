import os
import sys
import csv
import json
import stat
import shutil
import hashlib
from pathlib import Path
from collections import Counter

W = Path(os.environ["WORK"]).resolve()
A = Path(os.environ["KH_ARTICLE"]).resolve()
R = Path(os.environ["KH_RELEASE"]).resolve()
C = A / "06_MANIFESTS/CLEANUP_V1"
D = C / "RESIDUAL_V1"
Q = W / ".KH_SUP_RESIDUAL_QUARANTINE_V1"

def req(ok, msg):
    if not ok:
        raise RuntimeError("STOP: " + msg)

def load(p):
    return json.loads(p.read_text())

def save(p, data):
    with p.open("x") as f:
        json.dump(data, f, indent=2)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()

def mode(p):
    return stat.S_IMODE(p.stat().st_mode)

def owned(p):
    req(p.stat().st_uid == os.getuid(),
        "Foreign owner: " + str(p))

def verify_training():
    for r in load(C / "TRAIN_INPUTS.json").values():
        req(sha(r["path"]) == r["sha256"],
            "TRAIN drift: " + r["path"])

def verify_archives():

    main = load(R / "RELEASE_STATUS.json")

    req(
        sha(R / "KH_SUP_ARTICLE_FINAL.tar")
        == main["archive_sha256"],
        "Main archive drift"
    )

    for name in (
        "TRAIN_INPUTS_SUPPLEMENT",
        "RUNTIME_REPAIR_SUPPLEMENT"
    ):
        m = load(R / (name + "_MANIFEST.json"))

        req(
            sha(R / (name + ".tar"))
            == m["archive_sha256"],
            "Supplement drift: " + name
        )

    print("ALL_THREE_STORE_ARCHIVES_PASS")

def stage():

    req((C / "CLEANUP_COMPLETE.json").is_file(),
        "Main cleanup incomplete")

    req(not Q.exists(), "Existing residual quarantine")
    req(not (D / "PLAN.json").exists(), "Plan exists")

    rows = load(C / "PERMISSION_BLOCKED.json")

    req(len(rows) == 38, "Unexpected residual count")

    base = W / "KH_SUP_REF2000_V1/experiments"

    expected = {
        base / "baseline/campaign/atlas_n76_fullc_refresh_v2/payload/runs": 12,
        base / "new_baseline_complete_frozen/experiment/payload/runs": 14,
        base / "baseline_plus_modale_frozen/experiment/payload/runs": 12
    }

    protected = {
        Path(p).resolve()
        for p in load(C / "CLEANUP_PLAN.json")["protected_paths"]
    }

    plan = []

    for r in rows:

        p = Path(r["source"])

        req(p.resolve() == p, "Unexpected alias")
        req(p.parent in expected, "Unexpected parent")
        req(p.is_dir(), "Missing run: " + str(p))

        req(
            not any(
                x.is_relative_to(p)
                or p.is_relative_to(x)
                for x in protected
            ),
            "Protected dependency inside candidate: " + str(p)
        )

        owned(p)
        owned(p.parent)

        plan.append({
            "source": str(p),
            "destination": str(Q / p.relative_to(W)),
            "original_mode": mode(p)
        })

    req(
        Counter(Path(r["source"]).parent for r in plan)
        == expected,
        "Parent coverage mismatch"
    )

    parents = {
        str(p): mode(p)
        for p in expected
    }

    save(D / "PLAN.json", {
        "runs": plan,
        "parent_modes": parents
    })

    moved = []
    unlocked = []

    try:

        for name, old in parents.items():
            os.chmod(name, old | 0o700)

        for r in plan:

            src = Path(r["source"])
            dst = Path(r["destination"])

            dst.parent.mkdir(parents=True, exist_ok=True)

            os.chmod(src, r["original_mode"] | 0o700)
            unlocked.append(r)

            src.rename(dst)
            moved.append(r)

        verify_training()

        for r in plan:
            req(not os.path.lexists(r["source"]),
                "Original run still present")
            req(Path(r["destination"]).is_dir(),
                "Quarantined run missing")

    except Exception:

        for r in reversed(moved):
            Path(r["destination"]).rename(r["source"])

        for r in unlocked:
            os.chmod(r["source"], r["original_mode"])

        print("RESIDUAL_QUARANTINE_RESTORED")
        raise

    finally:

        for name, old in parents.items():
            os.chmod(name, old)

    save(D / "STAGE_CERTIFICATE.json", {
        "n_runs": len(plan),
        "plan_sha256": sha(D / "PLAN.json")
    })

    print("RESIDUAL_RUNS_QUARANTINED", len(plan))
    print("PARENT_PERMISSIONS_RESTORED")
    print("RESIDUAL_STAGE_PASS")
    print("NO_FILES_PERMANENTLY_DELETED")

def validate():

    cert = load(D / "STAGE_CERTIFICATE.json")

    req(cert["n_runs"] == 38, "Stage count mismatch")

    req(
        cert["plan_sha256"] == sha(D / "PLAN.json"),
        "Plan drift"
    )

    req((D / "SHOOTING_RUNTIME_PASS.txt").is_file(),
        "Classical smoke missing")

    job = (D / "JOBID.txt").read_text().strip()

    log = (D / "logs" / f"{job}_51.out").read_text()

    for marker in (
        "CLASSICAL_MODE_REPLAY_PASS",
        "SHOOTING_RUNTIME_PASS"
    ):
        req(marker in log, "Missing " + marker)

    for i in range(51):

        cert = load(
            D / "SMOKE" / f"TASK_{i:03d}/COMPLETE.json"
        )

        req(cert["index"] == i, "Smoke index drift")
        req(cert["n"] == 1, "Smoke count drift")

        p = Path(cert["pointwise"]["path"])

        req(
            sha(p) == cert["pointwise"]["sha256"],
            "Smoke checksum drift"
        )

        with p.open() as f:
            rows = list(csv.DictReader(f))

        req(len(rows) == 1, "Invalid smoke output")

        req(rows[0]["modal_status_agrees"] == "1",
            "Modal status drift")

        req(
            float(rows[0]["modal_metric_max_difference"])
            <= 1e-10,
            "Modal metric drift"
        )

    verify_training()
    verify_archives()

    print("RESIDUAL_RUNTIME_VALIDATION_PASS 52/52")

def commit():

    req(not (D / "COMPLETE.json").exists(),
        "Residual cleanup already complete")

    validate()

    plan = load(D / "PLAN.json")["runs"]

    # Verify the full scope before deleting anything.

    for r in plan:

        src = Path(r["source"])
        dst = Path(r["destination"])

        req(not os.path.lexists(src), "Source recreated")

        req(
            dst.resolve() == dst
            and dst.is_relative_to(Q)
            and dst.is_dir(),
            "Invalid quarantine destination"
        )

    # Unlock only the quarantined directories.

    for r in plan:

        dst = Path(r["destination"])

        for dirname, dirs, files in os.walk(
            dst, followlinks=False
        ):

            p = Path(dirname)

            owned(p)
            os.chmod(p, mode(p) | 0o700)

    # Delete only the 38 explicitly listed runs.

    for r in plan:

        shutil.rmtree(r["destination"])
        print("DELETED", r["source"])

    # Remove empty quarantine scaffolding.

    for dirname, dirs, files in os.walk(
        Q, topdown=False
    ):

        p = Path(dirname)

        if not any(p.iterdir()):
            p.rmdir()

    req(not Q.exists(), "Unexpected quarantine contents")

    save(D / "COMPLETE.json", {
        "deleted_runs": len(plan),
        "runtime_validation": "52/52"
    })

    print("RESIDUAL_CLEANUP_COMPLETE")
    print("DELETED_HISTORICAL_RUNS", len(plan))

if __name__ == "__main__":

    {
        "stage": stage,
        "validate": validate,
        "commit": commit
    }[sys.argv[1]]()
