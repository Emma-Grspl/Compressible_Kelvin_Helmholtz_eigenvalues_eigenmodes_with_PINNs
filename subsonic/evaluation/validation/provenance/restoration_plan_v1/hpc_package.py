#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,hashlib,json,os,shutil,tarfile,tempfile,time
from pathlib import Path

FORBIDDEN={'.pt','.pth','.ckpt','.npz','.npy','.png','.svg','.pdf','.jpg','.jpeg'}
MAX_BYTES=10*1024*1024
def digest_stream(src,dst=None):
    h=hashlib.sha256();n=0
    while True:
        b=src.read(1024*1024)
        if not b:break
        n+=len(b);h.update(b)
        if n>MAX_BYTES:raise RuntimeError('file exceeds 10 MiB safety cap')
        if dst is not None:dst.write(b)
    return h.hexdigest(),n
def allowed_source(p):
    rp=p.resolve(); roots=[Path(os.environ['WORK']).resolve(),Path(os.environ['STORE']).resolve()]
    return any(rp==r or r in rp.parents for r in roots)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--targets',type=Path,required=True);ap.add_argument('--search-results',type=Path,required=True);ap.add_argument('--output-parent',type=Path,required=True);a=ap.parse_args()
    targets=list(csv.DictReader(a.targets.open(newline='',encoding='utf-8')))
    results=list(csv.DictReader(a.search_results.open(newline='',encoding='utf-8')))
    if len(targets)!=23:raise SystemExit('targets must contain exactly 23 rows')
    stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());pkg=a.output_parent/f'KH_SUBSONIC_RESTORE_{stamp}'
    pkg.mkdir(parents=False,exist_ok=False);payload=pkg/'payload';payload.mkdir()
    manifest=[];rejected=[]
    for t in targets:
        exact=[r for r in results if r['target_id']==t['target_id'] and r['status']=='EXACT_SHA256']
        exact.sort(key=lambda r:(0 if r['discovery_method'].startswith('EXACT_PATH') else 1,0 if '/fswork/' in r['source_path'] else 1,r['source_path'],r['archive_member']))
        if not exact:
            rejected.append({**t,'reason':'NO_EXACT_SHA256_CANDIDATE'});continue
        c=exact[0];src=Path(c['source_path'])
        if not allowed_source(src) or not src.is_file() or src.is_symlink():
            rejected.append({**t,'reason':'SOURCE_OUTSIDE_WORK_STORE_OR_NONREGULAR'});continue
        if Path(t['historical_path']).suffix.lower() in FORBIDDEN or 'n340' in t['historical_path'].lower() or 'c49' in t['historical_path'].lower():
            rejected.append({**t,'reason':'FORBIDDEN_PATH_OR_TYPE'});continue
        dst=pkg/'payload'/t['package_relative_path']
        if dst.exists() or dst.is_symlink():raise RuntimeError(f'collision: {dst}')
        dst.parent.mkdir(parents=True,exist_ok=True)
        try:
            with dst.open('xb') as out:
                if c['candidate_kind']=='FILE':
                    with src.open('rb') as inp: got,size=digest_stream(inp,out)
                elif c['candidate_kind']=='TAR_MEMBER':
                    with tarfile.open(src,'r:*') as tf:
                        inp=tf.extractfile(c['archive_member'])
                        if inp is None:raise RuntimeError('archive member unreadable')
                        got,size=digest_stream(inp,out)
                else:raise RuntimeError('unsupported candidate kind')
            if got!=t['expected_sha256']:raise RuntimeError(f'rehash mismatch: {got}')
            if t['expected_size_bytes'] and size!=int(t['expected_size_bytes']):raise RuntimeError(f'size mismatch: {size}')
        except Exception as exc:
            if dst.exists(): dst.unlink()
            rejected.append({**t,'reason':str(exc)});continue
        manifest.append({'target_id':t['target_id'],'historical_path':t['historical_path'],'package_relative_path':t['package_relative_path'],
                         'publication_destination':t['publication_destination'],'sha256':got,'size_bytes':str(size),'source_path':str(src),
                         'candidate_kind':c['candidate_kind'],'archive_member':c['archive_member'],'discovery_method':c['discovery_method']})
    mf=['target_id','historical_path','package_relative_path','publication_destination','sha256','size_bytes','source_path','candidate_kind','archive_member','discovery_method']
    with (pkg/'PACKAGE_MANIFEST.csv').open('x',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=mf);w.writeheader();w.writerows(manifest)
    rf=list(targets[0])+['reason']
    with (pkg/'PACKAGE_REJECTED.csv').open('x',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rf,extrasaction='ignore');w.writeheader();w.writerows(rejected)
    shutil.copy2(a.targets,pkg/'RESTORE_TARGETS.csv');shutil.copy2(a.search_results,pkg/'HPC_SEARCH_RESULTS.csv')
    status={'expected':23,'packaged':len(manifest),'rejected':len(rejected),'complete':len(manifest)==23}
    (pkg/'PACKAGE_STATUS.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
    archive=a.output_parent/f'{pkg.name}.tar.gz'
    if archive.exists():raise RuntimeError(f'archive collision: {archive}')
    with tarfile.open(archive,'x:gz') as tf:tf.add(pkg,arcname=pkg.name,recursive=True)
    h=hashlib.sha256(archive.read_bytes()).hexdigest();(a.output_parent/f'{archive.name}.sha256').write_text(f'{h}  {archive.name}\n',encoding='ascii')
    print(json.dumps({**status,'package_dir':str(pkg),'archive':str(archive),'archive_sha256':h},indent=2))
    raise SystemExit(0 if status['complete'] else 2)
if __name__=='__main__':main()
