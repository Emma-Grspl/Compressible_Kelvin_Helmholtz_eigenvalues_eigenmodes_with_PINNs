#!/usr/bin/env python3
import csv, hashlib, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests/SHA256_VERIFICATION.csv"
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""): h.update(b)
    return h.hexdigest()
errors=[]
with MANIFEST.open(newline="", encoding="utf-8") as f:
    rows=list(csv.DictReader(f))
for row in rows:
    p=ROOT/row["target_relative_path"]
    if not p.is_file() or p.is_symlink(): errors.append(f"missing/non-regular: {p}"); continue
    got=digest(p)
    if got != row["target_sha256"]: errors.append(f"sha256 mismatch: {p}")
if any(x.is_file() for x in (ROOT/"assets").rglob("*")): errors.append("assets/ is not empty")
bad=[p for p in ROOT.rglob("*") if "n340" in p.as_posix().lower() or "c49" in p.as_posix().lower()]
if bad: errors.append(f"legacy N340/C49 paths found: {len(bad)}")
binary={".pt",".pth",".ckpt",".npz",".npy",".png",".svg",".pdf",".jpg",".jpeg",".gif",".webp"}
badbin=[p for p in ROOT.rglob("*") if p.is_file() and p.suffix.lower() in binary]
if badbin: errors.append(f"forbidden binary/image files found: {len(badbin)}")
if errors:
    print("FAIL")
    print("\n".join(errors))
    sys.exit(1)
print(f"OK: {len(rows)} copied files verified; assets empty; no N340/C49 path; no forbidden binary/image file")
