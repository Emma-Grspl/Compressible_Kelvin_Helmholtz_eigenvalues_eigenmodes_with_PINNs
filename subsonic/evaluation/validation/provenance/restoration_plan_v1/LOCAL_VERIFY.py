#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser(description='Read-only verification of a transferred restoration package')
    ap.add_argument('--package-dir',type=Path,required=True)
    ap.add_argument('--targets',type=Path,default=Path(__file__).with_name('RESTORE_TARGETS.csv'))
    ap.add_argument('--publication-root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--staging-root',type=Path,required=True,help='Must be outside KH_SUBSONIC_PUBLICATION_V1')
    ap.add_argument('--report',type=Path)
    a=ap.parse_args();pkg=a.package_dir.resolve();pub=a.publication_root.resolve();stage=a.staging_root.resolve()
    if stage==pub or pub in stage.parents or stage in pub.parents:raise SystemExit('staging root must be distinct from and outside publication repository')
    if not (pkg==stage or stage in pkg.parents):raise SystemExit('package-dir must be inside staging-root')
    targets=list(csv.DictReader(a.targets.open(newline='',encoding='utf-8')))
    if len(targets)!=23 or len({r['target_id'] for r in targets})!=23:raise SystemExit('targets must contain 23 unique rows')
    rows=[];expected=set()
    for t in targets:
        rel=Path('payload')/t['package_relative_path'];p=pkg/rel;expected.add(rel.as_posix())
        status='OK';notes=[]
        if not p.is_file() or p.is_symlink():status='MISSING_OR_NONREGULAR'
        else:
            got=digest(p)
            if got!=t['expected_sha256']:status='SHA256_MISMATCH';notes.append(got)
            if t['expected_size_bytes'] and p.stat().st_size!=int(t['expected_size_bytes']):status='SIZE_MISMATCH';notes.append(str(p.stat().st_size))
        dest=pub/t['publication_destination']
        if dest.exists() or dest.is_symlink():status='DESTINATION_COLLISION';notes.append(str(dest))
        rows.append({'target_id':t['target_id'],'historical_path':t['historical_path'],'package_path':str(p),'publication_destination':str(dest),'expected_sha256':t['expected_sha256'],'status':status,'notes':';'.join(notes)})
    actual={p.relative_to(pkg).as_posix() for p in (pkg/'payload').rglob('*') if p.is_file()}
    unexpected=sorted(actual-expected)
    symlinks=[str(p) for p in pkg.rglob('*') if p.is_symlink()]
    complete=all(r['status']=='OK' for r in rows) and len(actual)==23 and not unexpected and not symlinks
    result={'expected_targets':23,'payload_files':len(actual),'ok':sum(r['status']=='OK' for r in rows),'unexpected':unexpected,'symlinks':symlinks,'complete':complete,'files':rows}
    print(json.dumps(result,indent=2,ensure_ascii=False))
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True)
        with a.report.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,ensure_ascii=False);f.write('\n')
    return 0 if complete else 2
if __name__=='__main__':sys.exit(main())
