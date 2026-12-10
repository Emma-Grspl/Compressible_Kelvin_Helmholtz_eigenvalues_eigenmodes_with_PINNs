#!/usr/bin/env python3
import os
import re
import csv
import json
import hashlib
import shutil
from pathlib import Path
from collections import Counter, defaultdict

W = Path(os.environ["WORK"])
A = Path(os.environ["KH_ARTICLE"])
D = A / "05_ABLATIONS"
REC = D / "RECONCILIATION_V1"

OUT = D / "ARTICLE_TABLES_V1"
TMP = D / "ARTICLE_TABLES_V1.partial"

FOCUS = {
    "PINN_01", "PINN_02", "PINN_04",
    "PINN_13", "PINN_16"
}

STAGE4 = (
    W / "KH_SUP_REF2000_V1"
    / "experiments/stage4_expert_tuning/experiments"
)

MEGA = W / "KH_SUP_MEGA_EVAL_V1_20261130"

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

def readcsv(p):
    with Path(p).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def js(x):
    return json.dumps(x, sort_keys=True, default=str)

def save(p, data):
    with Path(p).open("x") as f:
        json.dump(data, f, indent=2, default=str)
        f.write("\n")

def writecsv(p, rows, fields=None):
    if fields is None:
        fields = sorted({k for r in rows for k in r})
    req(bool(fields), f"No CSV schema: {p}")
    with Path(p).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def integer(x):
    v = float(x)
    req(v.is_integer(), f"Not integer: {x}")
    return int(v)

def flag(x):
    s = str(x).strip().lower()
    if s in ("1", "1.0", "true", "yes"):
        return 1
    if s in ("0", "0.0", "false", "no"):
        return 0
    raise ValueError(f"Unknown pass flag: {x!r}")

def norm_parent(x):
    m = re.fullmatch(
        r"PINN[_-]?0?(\d{1,2})",
        str(x).strip(),
        re.I
    )
    if m:
        return f"PINN_{int(m.group(1)):02d}"
    return None

def pct(k, n):
    return round(100*k/n, 8) if n else ""

req(not OUT.exists(), "Tables already exist")
req(not TMP.exists(), "Previous incomplete extraction")

TMP.mkdir()

issues = []
sources = {}
historical = []
spectral = []
legacy_robust = []

# --------------------------------------------------
# 1. Snapshot the actual numerical evidence.
# --------------------------------------------------

def retain(path, expected=None):

    p = Path(path).resolve()

    req(p.is_file(), f"Missing source: {p}")

    digest = sha(p)

    if expected:
        req(digest == expected, f"Source SHA drift: {p}")

    if str(p) not in sources:

        relative = p.relative_to(W.resolve())
        dst = TMP / "evidence" / relative

        dst.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(p, dst)

        req(sha(dst) == digest, f"Copy SHA mismatch: {p}")

        sources[str(p)] = {
            "original_path": str(p),
            "archived_path": str(dst.relative_to(TMP)),
            "sha256": digest,
            "size": p.stat().st_size
        }

    return sources[str(p)]

def guarded(label, fn):
    try:
        fn()
        print("EXTRACTION_PASS", label)
    except Exception as exc:
        issues.append({
            "source_group": label,
            "error": repr(exc)
        })
        print("EXTRACTION_UNRESOLVED", label, repr(exc))

# --------------------------------------------------
# 2. Load reconciled training identities.
# --------------------------------------------------

runs = readcsv(REC / "TRAINED_RUNS_RECONCILED.csv")
identities = readcsv(REC / "CHECKPOINT_IDENTITIES.csv")

# Fix the previous classification of "pilots/".
runs = [
    r for r in runs
    if not any(
        p.lower() in ("pilot", "pilots", "pilot_runs")
        for p in Path(r["run_directory"]).parts
    )
]

runmap = {r["run_id"]: r for r in runs}

req(len(runmap) == len(runs), "Duplicate run ID")

by_sha = defaultdict(list)

for item in identities:
    if item["run_id"] in runmap:
        by_sha[item["checkpoint_sha256"]].append(item)

def metadata(digest, parent):

    matches = [
        x for x in by_sha.get(digest, [])
        if x["parent"] == parent
    ]

    ids = sorted({x["run_id"] for x in matches})

    if len(ids) != 1:
        return {
            "identity_status":
                "NO_MATCH" if not ids else "AMBIGUOUS",
            "matched_run_ids": js(ids)
        }

    r = runmap[ids[0]]

    return {
        "identity_status": "EXACT_SHA_MATCH",
        "matched_run_ids": js(ids),
        "run_id": ids[0],
        "training_campaign": r["campaign"],
        "training_variant": r["variant_recovered"],
        "seed": r["seed"],
        "n_spectral_anchors": r["n_spectral_anchors"],
        "n_modal_anchors": r["n_modal_anchors"],
        "spectral_width": r["spectral_width"],
        "spectral_depth": r["spectral_depth"],
        "modal_width": r["modal_width"],
        "modal_depth": r["modal_depth"],
        "modal_representation": r["modal_representation"],
        "training_steps": r["training_steps"],
        "learning_rates": r["learning_rates"],
        "intervention_metadata": r["recovered_interventions"],
        "run_directory": r["run_directory"],
        "config_path": r["config_path"],
        "config_sha256": r["config_sha256"]
    }

# --------------------------------------------------
# 3. FIX1: authoritative final comparisons.
# --------------------------------------------------

fix1 = []

for r in readcsv(REC / "ABLATION_TABLE_FIX1.csv"):

    digest = r["checkpoint_sha256"]

    evidence = retain(
        r["source"], r["source_sha256"]
    )

    fix1.append({
        **r,
        **metadata(digest, r["parent"]),
        "evidence": evidence["archived_path"]
    })

req(len(fix1) == 24, "Unexpected FIX1 focus row count")

writecsv(TMP / "01_FIX1_COMPARISON.csv", fix1)

print("FIX1_ROWS", len(fix1))

# --------------------------------------------------
# 4. Historical S5/S8 scores.
# --------------------------------------------------

def add_historical(
    family, candidate, parent, digest,
    n, s5, s8, joint, unknown, source,
    control="", control_joint=""
):

    req(n > 0, "Empty evaluation")
    req(0 <= unknown <= n, "Invalid unknown count")
    req(0 <= s5 <= n, "Invalid S5 count")
    req(0 <= s8 <= n-unknown, "Invalid S8 count")
    req(0 <= joint <= min(s5, s8), "Invalid joint count")

    entry = retain(source)

    historical.append({
        "family": family,
        "parent": parent,
        "candidate": candidate,
        "checkpoint_sha256": digest,
        "n_targets": n,
        "s5_pass": s5,
        "s8_confirmed_pass": s8,
        "joint_confirmed_pass": joint,
        "modal_unknown": unknown,
        "s5_pct": pct(s5, n),
        "s8_confirmed_pct": pct(s8, n),
        "joint_confirmed_pct": pct(joint, n),
        "same_seed_control": control,
        "same_seed_control_joint": control_joint,
        "protocol": "HISTORICAL_S5S8_NOT_FIX1",
        "source": entry["original_path"],
        "source_sha256": entry["sha256"],
        "evidence": entry["archived_path"],
        **metadata(digest, parent)
    })

def focus_lastday(family, root, filename, reportname):

    root = root / "EVAL_REF2000_S5S8_V1"
    p = root / filename
    report_path = root / reportname

    report = load(report_path)

    retain(report_path)
    retain(p, report.get("summary_sha256"))

    for r in readcsv(p):

        if r["parent"] not in FOCUS:
            continue

        candidate = r["candidate"]

        certpath = (
            root / "workers" / candidate / "RESULT.json"
        )
        cert = load(certpath)

        retain(certpath)

        req(
            cert["checkpoint_sha256"]
            == r["best_checkpoint_sha256"],
            f"Checkpoint identity mismatch {candidate}"
        )

        n = integer(r["n"])
        joint = integer(r["new_joint"])
        s5 = integer(r["new_s5"])
        unknown = integer(r["modal_unknown"])

        s8 = (
            integer(r["JOINT_PASS"])
            + integer(r["SPECTRAL_ONLY_FAIL"])
        )

        req(
            joint == integer(r["JOINT_PASS"]),
            "Joint category mismatch"
        )

        req(integer(cert["n"]) == n, "Count mismatch")
        req(integer(cert["new_joint"]) == joint,
            "Joint certificate mismatch")
        req(integer(cert["new_s5"]) == s5,
            "S5 certificate mismatch")
        req(integer(cert["modal_unknown"]) == unknown,
            "Unknown certificate mismatch")

        add_historical(
            family, candidate, r["parent"],
            r["best_checkpoint_sha256"],
            n, s5, s8, joint, unknown, p,
            r["same_seed_control"],
            r["same_seed_control_joint"]
        )

    for f in root.glob("POINTWISE*.csv"):
        retain(f)

    for f in root.glob("PAIRED*.csv"):
        retain(f)

guarded("FOCUS5", lambda: focus_lastday(
    "FOCUS5",
    W / "KH_SUP_FOCUS5_ABLATIONS_V1_20261130",
    "SUMMARY_6_S5S8.csv",
    "REPORT_FOCUS5.json"
))

# LASTDAY report name is not assumed.
def lastday():
    root = W / "KH_SUP_LASTDAY_ABLATIONS_V1_20261201"
    e = root / "EVAL_REF2000_S5S8_V1"

    candidates = []

    for p in e.glob("REPORT*.json"):
        obj = load(p)
        if obj.get("summary_sha256") == sha(
            e / "SUMMARY_8_S5S8.csv"
        ):
            candidates.append(p)

    req(len(candidates) == 1,
        f"Ambiguous LASTDAY report: {candidates}")

    focus_lastday(
        "LASTDAY", root,
        "SUMMARY_8_S5S8.csv",
        candidates[0].name
    )

guarded("LASTDAY", lastday)

def mega_scores():

    root = MEGA / "S8_24_CHECKPOINTS_V2"
    rec = root / "REPORT_RECONCILED_V1"

    p = rec / "S8_SUMMARY_24.csv"
    rp = rec / "REPORT_S8.json"

    report = load(rp)

    retain(rp)
    retain(p, report.get("summary_sha256"))
    retain(root / "MANIFEST_S8.json")

    retain(
        rec / "S8_POINTWISE_ALL_CANDIDATES.csv",
        report.get("pointwise_sha256")
    )

    for r in readcsv(p):

        if r["parent"] not in FOCUS:
            continue

        n = integer(r["n"])
        unknown = integer(r["MODAL_NOT_EVALUATED"])

        add_historical(
            "MEGA", r["candidate"], r["parent"],
            r["checkpoint_sha256"], n,
            integer(r["new_s5"]),
            integer(r["new_modal_pass"]),
            integer(r["new_joint_pass"]),
            unknown, p
        )

    s5root = MEGA / "S5_24_CHECKPOINTS_V1"

    for name in (
        "REPORT_S5.json",
        "MANIFEST_S5.json",
        "S5_SUMMARY_24.csv",
        "S5_POINTWISE_ALL.csv"
    ):
        retain(s5root / name)

guarded("MEGA", mega_scores)

def direct_scores(campaign, evalname, parent):

    root = W / campaign / evalname

    retain(root / "REPORT_DIRECT.json")

    for worker in sorted((root / "workers").iterdir()):

        if not worker.is_dir():
            continue

        certpath = worker / "RESULT.json"
        p = worker / "POINTWISE_S5_S8.csv"

        if not certpath.is_file():
            continue

        cert = load(certpath)

        retain(certpath)
        retain(p, cert["pointwise_sha256"])

        rows = readcsv(p)

        n = len(rows)

        req(n == integer(cert["n"]), "Direct count mismatch")

        s5 = sum(flag(r["new_s5_pass"]) for r in rows)
        joint = sum(flag(r["new_joint_pass"]) for r in rows)

        unknown = integer(cert["unknown"])

        categories = Counter(
            r["new_joint_class"] for r in rows
        )

        s8 = (
            categories["JOINT_PASS"]
            + categories["SPECTRAL_ONLY_FAIL"]
        )

        req(categories["JOINT_PASS"] == joint,
            f"Direct class mismatch: {categories}")

        req(
            categories["MODAL_NOT_EVALUATED"] == unknown,
            f"Direct unknown mismatch: {categories}"
        )

        req(joint == integer(cert["joint"]),
            "Direct joint certificate mismatch")

        add_historical(
            "DIRECT",
            cert["candidate"], parent,
            cert["checkpoint_sha256"],
            n, s5, s8, joint, unknown, p,
            control_joint=cert["control_joint"]
        )

guarded("DIRECT_PINN01", lambda: direct_scores(
    "KH_SUP_SUB2SUP_DIRECT_P01_V1_20261202",
    "EVAL_REF2000_S5S8_V2", "PINN_01"
))

guarded("DIRECT_PINN02", lambda: direct_scores(
    "KH_SUP_SUB2SUP_DIRECT_H2A_V1_20261201",
    "EVAL_REF2000_S5S8_V1", "PINN_02"
))

writecsv(
    TMP / "02_HISTORICAL_S5S8.csv",
    historical
)

# --------------------------------------------------
# 5. Historical spectral-only comparisons.
# --------------------------------------------------

def add_spectral(family, parent, variant, rows,
                 pass_field, source, control_field=None):

    ids = [r["target_id"] for r in rows]

    req(len(ids) == len(set(ids)),
        "Duplicated target within comparison group")

    n = len(rows)
    success = sum(flag(r[pass_field]) for r in rows)

    control = (
        sum(flag(r[control_field]) for r in rows)
        if control_field else ""
    )

    entry = retain(source)

    spectral.append({
        "family": family,
        "parent": parent,
        "variant": variant,
        "n_targets": n,
        "spectral_pass": success,
        "spectral_pct": pct(success, n),
        "control_spectral_pass": control,
        "modal_pass": "",
        "joint_pass": "",
        "protocol": "HISTORICAL_SPECTRAL_ONLY",
        "checkpoint_identity": "NOT_CERTIFIED_BY_SHA",
        "target_ids_sha256": hashlib.sha256(
            js(sorted(ids)).encode()
        ).hexdigest(),
        "source": entry["original_path"],
        "source_sha256": entry["sha256"],
        "evidence": entry["archived_path"]
    })

def grouped_spectral(
    family, p, parentfield, variantfield,
    newfield, controlfield
):

    groups = defaultdict(list)

    for r in readcsv(p):

        parent = norm_parent(r[parentfield])

        if parent in FOCUS:
            groups[parent, r[variantfield]].append(r)

    req(bool(groups), "No identifiable focus groups")

    for (parent, variant), rows in groups.items():

        add_spectral(
            family, parent, variant, rows,
            newfield, p, controlfield
        )

guarded("GEOMETRY", lambda: grouped_spectral(
    "GEOMETRY",
    W / "KH_SUP_N120_GEOMETRY_JOINT_V1_20261127"
    / "results/DIRECT_GEOMETRY_COMPARE/POINTWISE.csv",
    "expert", "candidate", "new_pass", "baseline_pass"
))

guarded("SPECTRAL_REFINE", lambda: grouped_spectral(
    "SPECTRAL_REFINE",
    W / "KH_SUP_N120_SPECTRAL_REFINE_V1_20261127"
    / "results/DIRECT_COMPARE/POINTWISE.csv",
    "expert", "variant", "s5_new", "s5_original"
))

def multisplit():

    p = (
        W / "KH_SUP_N120_MULTISPLIT_V1_20261127"
        / "results/DIRECT_S5_GLOBAL_V1"
        / "DIRECT_POINTWISE_TARGET_512.csv"
    )

    groups = defaultdict(list)

    for r in readcsv(p):
        parent = norm_parent(r["expert"])
        if parent in FOCUS:
            groups[parent].append(r)

    for parent, rows in groups.items():

        for variant in ("ORIGINAL", "CONTROL", "SPLIT"):
            add_spectral(
                "MULTISPLIT", parent, variant, rows,
                variant + "_s5_pass", p,
                "ORIGINAL_s5_pass"
            )

guarded("MULTISPLIT", multisplit)

def h1h2():

    p = (
        W / "KH_SUP_N120_H1H2_SPLIT02_V1_20261126"
        / "results/H1H2_DIRECT_REF2000_S5_V1"
        / "PINN02_32_S5_POINTWISE.csv"
    )

    rows = readcsv(p)

    for variant in ("ORIGINAL", "H1", "H2"):
        add_spectral(
            "H1H2", "PINN_02", variant, rows,
            variant + "_pass", p, "ORIGINAL_pass"
        )

guarded("H1H2", h1h2)

def n160():

    p = (
        W / "KH_SUP_N160_REPLACEMENT_V3_20261129"
        / "results/DIRECT_S5_N160_V1"
        / "N160_VS_COMPOSITE_POINTWISE_392.csv"
    )

    groups = defaultdict(list)

    for r in readcsv(p):
        parent = norm_parent(r["expert"])
        if parent in FOCUS:
            groups[parent].append(r)

    for parent, rows in groups.items():
        add_spectral(
            "N160_REPLACEMENT", parent, "N160",
            rows, "new_pass", p, "baseline_pass"
        )

guarded("N160_REPLACEMENT", n160)

writecsv(
    TMP / "03_HISTORICAL_SPECTRAL_ONLY.csv",
    spectral
)

# --------------------------------------------------
# 6. Historical anchor density and old robustness.
# --------------------------------------------------

def density():

    root = STAGE4 / "S4AB_ALL_N_FINAL_TABLE_V1_20261115"

    p = root / "01_ALL_N_BASELINE_COMPARISON.csv"

    entry = retain(p)

    rows = [
        {
            **r,
            "evaluation_scope": "LEGACY_STAGE4_NOT_FIX1",
            "evidence": entry["archived_path"],
            "evidence_sha256": entry["sha256"]
        }
        for r in readcsv(p)
    ]

    writecsv(
        TMP / "04_ANCHOR_DENSITY_GLOBAL.csv",
        rows
    )

    print("DENSITY_ROWS", len(rows))

guarded("ANCHOR_DENSITY", density)

def old_robustness(family, path):

    entry = retain(path)

    groups = defaultdict(list)

    for r in readcsv(path):

        parent = norm_parent(r["pinn_id"])

        if parent not in FOCUS:
            continue

        key = (
            r["budget"],
            r["seed_group"],
            r["atlas_token"],
            parent,
            r["checkpoint_policy"]
        )

        groups[key].append(r)

    for key, rows in groups.items():

        budget, seed, atlas, parent, policy = key

        ids = [r["target_id"] for r in rows]

        req(len(ids) == len(set(ids)),
            "Duplicate historical targets")

        n = len(rows)

        s5 = sum(flag(r["spectral_pass"]) for r in rows)
        s8 = sum(flag(r["modal_pass"]) for r in rows)
        joint = sum(flag(r["joint_pass"]) for r in rows)

        legacy_robust.append({
            "family": family,
            "budget": budget,
            "seed_group": seed,
            "atlas_token": atlas,
            "parent": parent,
            "checkpoint_policy": policy,
            "n_targets": n,
            "spectral_pass": s5,
            "modal_pass": s8,
            "joint_pass": joint,
            "spectral_pct": pct(s5, n),
            "modal_pct": pct(s8, n),
            "joint_pct": pct(joint, n),
            "protocol": "LEGACY_STAGE4_NOT_FIX1",
            "checkpoint_identity": "HISTORICAL_ATLAS_TOKEN",
            "source_sha256": entry["sha256"],
            "evidence": entry["archived_path"]
        })

guarded("LEGACY_N120_N125_N127", lambda: old_robustness(
    "N120_N125_N127",
    STAGE4
    / "S4AB_SEEDROBUST_N120_N125_N127_REF2000_V1_20261115"
    / "results/01_ALL9_POINTWISE.csv"
))

guarded("LEGACY_N130", lambda: old_robustness(
    "N130",
    STAGE4
    / "S4AB_N130_S2_S3_REF2000_EVAL_V1_20261117"
    / "results/02_N130_S1_S2_S3_POINTWISE_6000.csv"
))

writecsv(
    TMP / "05_LEGACY_ROBUSTNESS_PER_PINN.csv",
    legacy_robust
)

# --------------------------------------------------
# 7. Catalogue: all discovered runs, without inventing
#    scores for experiments without exact associations.
# --------------------------------------------------

associated = defaultdict(list)

for row in fix1 + historical:

    if row.get("identity_status") == "EXACT_SHA_MATCH":
        associated[row["run_id"]].append(row)

catalogue = []

for r in runs:

    scores = associated[r["run_id"]]

    catalogue.append({
        **r,
        "n_exactly_associated_score_records": len(scores),
        "score_status": (
            "EXACT_CHECKPOINT_SCORE_ASSOCIATION"
            if scores else
            "NO_EXACT_SCORE_ASSOCIATION_IN_EXTRACTED_TABLES"
        )
    })

writecsv(
    TMP / "06_EXPERIMENT_CATALOGUE.csv",
    catalogue
)

# Preserve remaining uncertainties.
prior_issues = load(
    REC / "RECONCILIATION_ISSUES.json"
)

save(
    TMP / "EXTRACTION_ISSUES.json",
    {
        "previous_reconciliation_issues": prior_issues,
        "new_extraction_issues": issues
    }
)

save(
    TMP / "SOURCE_MANIFEST.json",
    {
        "sources": list(sources.values()),
        "n_sources": len(sources),
        "original_files_modified": False,
        "no_training_launched": True,
        "protocols_not_pooled": True
    }
)

summary = {
    "fix1_rows": len(fix1),
    "historical_s5s8_rows": len(historical),
    "historical_spectral_only_rows": len(spectral),
    "legacy_robustness_rows": len(legacy_robust),
    "catalogued_run_records_excluding_pilots": len(catalogue),
    "runs_with_exact_score_association": len(associated),
    "archived_evidence_files": len(sources),
    "extraction_issues": len(issues)
}

save(TMP / "TABLES_SUMMARY.json", summary)

TMP.rename(OUT)

# --------------------------------------------------
# 8. Compact terminal output for article preparation.
# --------------------------------------------------

print("\n========== HISTORICAL S5/S8 ==========")

for parent in sorted(FOCUS):

    print("\n", parent)

    for r in historical:

        if r["parent"] != parent:
            continue

        print(
            r["candidate"],
            "N", r["n_targets"],
            "S5", r["s5_pass"],
            "S8_CONFIRMED", r["s8_confirmed_pass"],
            "JOINT", r["joint_confirmed_pass"],
            "UNKNOWN", r["modal_unknown"],
            "IDENTITY", r["identity_status"]
        )

print("\n========== SPECTRAL ONLY ==========")

for r in spectral:
    print(
        r["family"], r["parent"], r["variant"],
        "N", r["n_targets"],
        "SPECTRAL", r["spectral_pass"],
        "CONTROL", r["control_spectral_pass"]
    )

print("\n========== ANCHOR DENSITY ==========")

densitypath = OUT / "04_ANCHOR_DENSITY_GLOBAL.csv"

if densitypath.is_file():

    for r in readcsv(densitypath):
        print(
            r["budget"],
            "N", r["n_test"],
            "SPECTRAL", r["spectral_n"],
            "MODAL", r["modal_n"],
            "JOINT", r["joint_n"],
            "JOINT_PCT", r["joint_pct"]
        )

print("\n========== ISSUES ==========")

for item in issues:
    print(json.dumps(item))

print("PREVIOUS_RECONCILIATION_ISSUES", prior_issues)

print("\n========== ARTICLE TABLES ==========")

print(json.dumps(summary, indent=2))

print("OUTPUT", OUT)

if issues:
    print("ARTICLE_TABLES_PARTIAL_PASS")
else:
    print("ARTICLE_TABLES_EXTRACTION_PASS")

print("NO_TRAINING_LAUNCHED")
print("NO_ORIGINAL_FILES_MODIFIED")
