#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, hashlib, os, tarfile
from collections import defaultdict
from pathlib import Path

PRUNE = {'.git','__pycache__','.ipynb_checkpoints','supersonic','cgl','part_ii','part_iii','n340','c49','logs','slurm_logs'}
TAR_SUFFIXES = ('.tar','.tar.gz','.tgz','.tar.xz','.txz','.tar.bz2','.tbz2')

def digest_stream(f):
    h=hashlib.sha256(); size=0
    while True:
        b=f.read(1024*1024)
        if not b: break
        size += len(b); h.update(b)
    return h.hexdigest(), size

def digest_file(p):
    with p.open('rb') as f: return digest_stream(f)

def forbidden(p):
    parts={x.lower() for x in p.parts}
    low=p.as_posix().lower()
    return bool(parts & PRUNE) or 'n340' in low or 'c49' in low

def walk_files(root, wanted_basenames=None):
    if not root.is_dir(): return
    for current, dirs, files in os.walk(root, followlinks=False):
        cp=Path(current)
        dirs[:] = [d for d in dirs if d.lower() not in PRUNE and not (cp/d).is_symlink()]
        if forbidden(cp): dirs[:]=[]; continue
        for name in files:
            if wanted_basenames is not None and name not in wanted_basenames: continue
            p=cp/name
            if p.is_file() and not p.is_symlink(): yield p

def add_candidate(out, target, kind, source, member, method):
    try:
        if kind == 'FILE':
            got, size=digest_file(source)
        else:
            with tarfile.open(source, 'r:*') as tf:
                obj=tf.extractfile(member)
                if obj is None: return
                got,size=digest_stream(obj)
    except Exception as exc:
        out.append(dict(target_id=target['target_id'], historical_path=target['historical_path'], expected_sha256=target['expected_sha256'],
                        candidate_kind=kind, source_path=str(source), archive_member=member or '', discovery_method=method,
                        candidate_size_bytes='', candidate_sha256='', status='READ_ERROR', notes=str(exc)))
        return
    status='EXACT_SHA256' if got == target['expected_sha256'] else 'HASH_DIVERGENT'
    if target['expected_size_bytes'] and int(target['expected_size_bytes']) != size:
        status = 'SIZE_DIVERGENT' if status != 'EXACT_SHA256' else 'EXACT_SHA256_SIZE_MANIFEST_MISMATCH'
    out.append(dict(target_id=target['target_id'], historical_path=target['historical_path'], expected_sha256=target['expected_sha256'],
                    candidate_kind=kind, source_path=str(source), archive_member=member or '', discovery_method=method,
                    candidate_size_bytes=str(size), candidate_sha256=got, status=status, notes=''))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--targets', required=True, type=Path)
    ap.add_argument('--output-dir', required=True, type=Path)
    args=ap.parse_args()
    with args.targets.open(newline='',encoding='utf-8') as f: targets=list(csv.DictReader(f))
    if len(targets)!=23 or len({r['target_id'] for r in targets})!=23: raise SystemExit('RESTORE_TARGETS must contain 23 unique targets')
    work=Path(os.environ['WORK'])
    store=Path(os.environ['STORE'])
    store_roots=[store/'These_PINN_KH_RT_ARCHIVE/subsonic_old_article_20261007', store/'These_PINN_KH_RT_ARCHIVES/subsonic']
    exact_bases=[('WORK',work),('WORK_THESE',work/'These_PINN_KH_RT')]+[(f'STORE_{i+1}',p) for i,p in enumerate(store_roots)]
    scan_roots=[
        ('WORK_PART_I',work/'These_PINN_KH_RT/Part_I'),
        ('WORK_P3',work/'C50_N720_BASELINE_FULL_MODAL_RELEASE_v1'),
        ('WORK_DATA',work/'KH_C50_N720_DATASETS_v1'),
    ]+[(f'STORE_{i+1}',p) for i,p in enumerate(store_roots)]
    found=defaultdict(list); seen=set(); rows=[]
    def probe(target,p,method):
        key=(target['target_id'],str(p.resolve()) if p.exists() else str(p))
        if key in seen or not p.is_file() or p.is_symlink() or forbidden(p): return
        seen.add(key); add_candidate(rows,target,'FILE',p,'',method); found[target['target_id']].append(rows[-1])
    # 1. Exact historical paths.
    for t in targets:
        hist=Path(t['historical_path'])
        for label,base in exact_bases:
            probe(t,base/hist,f'EXACT_PATH:{label}')
            if hist.parts and hist.parts[0]=='These_PINN_KH_RT': probe(t,base/Path(*hist.parts[1:]),f'EXACT_PATH_STRIPPED:{label}')
    # 2. Basename search in constrained subsonic roots only.
    by_name=defaultdict(list)
    for t in targets: by_name[t['basename']].append(t)
    for label,root in scan_roots:
        for p in walk_files(root,set(by_name)):
            for t in by_name[p.name]: probe(t,p,f'BASENAME:{label}')
    # 3. Targeted TAR inspection only for targets with no exact match so far.
    unresolved=[t for t in targets if not any(r['status']=='EXACT_SHA256' for r in found[t['target_id']])]
    if unresolved and os.environ.get('ENABLE_TAR_SCAN','1') == '1':
        wanted={t['basename'] for t in unresolved}; by_unresolved=defaultdict(list)
        for t in unresolved: by_unresolved[t['basename']].append(t)
        archives=[]; limit=int(os.environ.get('MAX_TAR_ARCHIVES','200'))
        for label,root in scan_roots:
            for p in walk_files(root):
                if p.name.lower().endswith(TAR_SUFFIXES): archives.append((label,p))
                if len(archives)>=limit: break
            if len(archives)>=limit: break
        for label,archive in archives:
            try:
                with tarfile.open(archive,'r:*') as tf:
                    members=[m for m in tf if m.isfile() and Path(m.name).name in wanted and not forbidden(Path(m.name))]
                for m in members:
                    for t in by_unresolved[Path(m.name).name]:
                        add_candidate(rows,t,'TAR_MEMBER',archive,m.name,f'TARGETED_TAR:{label}')
                        found[t['target_id']].append(rows[-1])
            except (tarfile.TarError,OSError):
                continue
    # One explicit NOT_FOUND row if no candidate of any kind exists.
    for t in targets:
        if not found[t['target_id']]:
            rows.append(dict(target_id=t['target_id'],historical_path=t['historical_path'],expected_sha256=t['expected_sha256'],
                             candidate_kind='',source_path='',archive_member='',discovery_method='',candidate_size_bytes='',
                             candidate_sha256='',status='NOT_FOUND',notes='No exact-path, basename, or targeted TAR candidate'))
    fields=['target_id','historical_path','expected_sha256','candidate_kind','source_path','archive_member','discovery_method','candidate_size_bytes','candidate_sha256','status','notes']
    out=args.output_dir/'HPC_SEARCH_RESULTS.csv'
    with out.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    exact=sum(any(r['status']=='EXACT_SHA256' for r in rows if r['target_id']==t['target_id']) for t in targets)
    divergent=sum(1 for r in rows if r['status'] in {'HASH_DIVERGENT','SIZE_DIVERGENT','EXACT_SHA256_SIZE_MANIFEST_MISMATCH'})
    (args.output_dir/'HPC_SEARCH_SUMMARY.md').write_text(
        f'# HPC search summary\n\n- Targets: 23\n- Targets with at least one exact SHA256: {exact}\n- Divergent/anomalous candidates: {divergent}\n- Unresolved targets: {23-exact}\n\nNo source file was modified.\n',encoding='utf-8')
    print(f'exact={exact} unresolved={23-exact} candidates={len(rows)} output={out}')

if __name__=='__main__': main()
