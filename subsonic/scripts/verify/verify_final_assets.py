#!/usr/bin/env python3
"""Verify final figure/table/showcase assets and frozen scientific counts."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "validation/scientific_assets_20261123"


def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def check_manifest(path: Path) -> tuple[int,list[str]]:
    errors=[]
    rows=list(csv.DictReader(path.open(encoding="utf-8")))
    for row in rows:
        target=ROOT/row["relative_path"]
        if not target.is_file(): errors.append(f"missing:{row['relative_path']}")
        elif target.stat().st_size!=int(row["size_bytes"]): errors.append(f"size:{row['relative_path']}")
        elif digest(target)!=row["sha256"]: errors.append(f"sha256:{row['relative_path']}")
    return len(rows),errors


def main() -> None:
    REPORT_DIR.mkdir(parents=True,exist_ok=True)
    checks=[]; errors=[]
    manifests=[
        ROOT/"assets/full/audit_exports/GENERATED_CORE_ASSET_MANIFEST.csv",
        ROOT/"assets/full/audit_exports/GENERATED_FINAL_SCIENTIFIC_ASSET_MANIFEST.csv",
        ROOT/"assets/full/audit_exports/GENERATED_SHOWCASE_ASSET_MANIFEST.csv",
    ]
    manifest_counts={}
    for manifest in manifests:
        count,problems=check_manifest(manifest);manifest_counts[manifest.name]=count;errors.extend(problems)
        checks.append({"check":f"manifest:{manifest.name}","status":"PASS" if not problems else "FAIL","detail":f"{count} entries; {len(problems)} mismatches"})

    final_rows=list(csv.DictReader(manifests[1].open(encoding="utf-8")))
    pdfs=[ROOT/r["relative_path"] for r in final_rows if r["relative_path"].endswith(".pdf")]
    for path in pdfs:
        info=subprocess.run(["pdfinfo",str(path)],capture_output=True,text=True,check=True).stdout
        if "Pages:           1" not in info: errors.append(f"pdf-pages:{path.relative_to(ROOT)}")
    checks.append({"check":"final scientific PDFs","status":"PASS" if len(pdfs)==16 else "FAIL","detail":f"{len(pdfs)} single-page PDFs parsed by pdfinfo"})

    svgs=[ROOT/r["relative_path"] for r in final_rows if r["relative_path"].endswith(".svg")]
    bad_svg=[]
    for path in svgs:
        root=ET.parse(path).getroot()
        if not root.attrib.get("viewBox"):bad_svg.append(path.name)
    errors.extend(f"svg-viewBox:{x}" for x in bad_svg)
    checks.append({"check":"final scientific SVGs","status":"PASS" if len(svgs)==16 and not bad_svg else "FAIL","detail":f"{len(svgs)} SVGs; {len(bad_svg)} invalid viewBoxes"})

    pngs=[ROOT/r["relative_path"] for r in final_rows if r["relative_path"].endswith(".png")]
    min_dim=None
    for path in pngs:
        with Image.open(path) as image:
            dims=min(image.size);min_dim=dims if min_dim is None else min(min_dim,dims)
            image.verify()
    checks.append({"check":"final scientific PNGs","status":"PASS" if len(pngs)==16 and (min_dim or 0)>=1700 else "FAIL","detail":f"{len(pngs)} PNGs; minimum short dimension {min_dim}px"})

    counts={
        "classical_train_npz":len(list((ROOT/"data/classical/train/TRAIN_720").glob("*.npz"))),
        "classical_test_npz":len(list((ROOT/"data/classical/test/SEALED_TEST_2000").glob("*.npz"))),
        "p1_checkpoints":len(list((ROOT/"models/p1_best").glob("**/*.pt"))),
        "p2_checkpoints":len(list((ROOT/"models/p2_best").glob("**/*.pt"))),
        "p3_joint_checkpoints":len(list((ROOT/"models/p3_atlas").glob("**/joint/model_state.pt"))),
    }
    expected={"classical_train_npz":720,"classical_test_npz":2000,"p1_checkpoints":5,"p2_checkpoints":10,"p3_joint_checkpoints":50}
    checks.append({"check":"frozen cardinalities","status":"PASS" if counts==expected else "FAIL","detail":json.dumps(counts,sort_keys=True)})
    if counts!=expected:errors.append(f"cardinalities:{counts}")

    p3=pd.read_csv(ROOT/"results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/C50_N720_SPECTRAL_MODAL_FULL_01/final_evaluation/SEALED_RESULTS.csv")
    configs=pd.read_csv(ROOT/"results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3/P4_ORIGINAL_VS_RESCORED_JOINT_SUCCESS_21.csv")
    points=pd.read_csv(ROOT/"results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3/P4_POINTWISE_SPECTRAL_ERROR_BOUNDS_42000.csv",low_memory=False)
    scientific={"p3_rows":len(p3),"p3_joint_pass":int(p3.historical_six_threshold_pass.astype(bool).sum()),"p4_rows":len(points),"p4_rescoring_promoted":int(configs.rescoring_promoted.sum()),"p4_configurations":len(configs)}
    scientific_expected={"p3_rows":2000,"p3_joint_pass":1984,"p4_rows":42000,"p4_rescoring_promoted":834,"p4_configurations":21}
    checks.append({"check":"frozen scientific controls","status":"PASS" if scientific==scientific_expected else "FAIL","detail":json.dumps(scientific,sort_keys=True)})
    if scientific!=scientific_expected:errors.append(f"scientific:{scientific}")

    catalog=list(csv.DictReader((ROOT/"assets/full/ASSET_CATALOG.csv").open(encoding="utf-8")))
    statuses=Counter(r["status"] for r in catalog)
    status_expected=Counter({"GENERATED":37,"READY":5,"NEEDS_REVIEW":6,"BLOCKED":2})
    checks.append({"check":"asset catalogue","status":"PASS" if len(catalog)==50 and statuses==status_expected else "FAIL","detail":f"50 rows expected; {dict(statuses)}"})
    if len(catalog)!=50 or statuses!=status_expected:errors.append(f"catalog:{len(catalog)}:{dict(statuses)}")

    output={"status":"PASS" if not errors else "FAIL","manifest_counts":manifest_counts,"checks":checks,"errors":errors}
    (REPORT_DIR/"FINAL_ASSET_QA.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    with (REPORT_DIR/"FINAL_ASSET_QA.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["check","status","detail"]);w.writeheader();w.writerows(checks)
    print(json.dumps(output,indent=2))
    if errors:raise SystemExit(1)


if __name__=="__main__":main()
