#!/usr/bin/env python3
"""Verified, copy-only freeze of the baseline N76 atlas and relevant upstream evidence.

Never edits source. Creates new experiments/baseline directory atomically; refuses overwrite.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import time
import uuid

CHARTS=('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32')
PROJECTS=(
    'atlas_n76_fullc_refresh_v2',
    'atlas_n76_anchors_rebuild_v2',
    'atlas_n76_anchor06_recheck_v3',
    'atlas_n76_ref2000_spectral_audit_v1',
    'atlas_n76_baseline_modal_audit_v1',
    'ref2000_branch_audit_v1',
    'ref2000_production_v2',
    'ref2000_recovery_v3',
    'p1_calibration_v1',
    'p1_robust_reaudit_v5',
    'p2_domain_scout_v1',
    'p3_branch_modal_qual_v1',
)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def readj(path):return json.loads(Path(path).read_text())

def sources(args):
    root=args.root;repo=args.repo
    dirs={f'campaign/{name}':root/name for name in PROJECTS}
    dirs.update({'repository_code/src':repo/'src',
                 'repository_code/scripts/pinn_supersonic':repo/'scripts/pinn_supersonic',
                 'freeze_toolkit':args.kit})
    prepared=root/'atlas_n76_fullc_refresh_v2/payload'
    man=readj(prepared/'MANIFEST.json')
    if set(man['charts'])!=set(CHARTS):raise RuntimeError('Expected 12 baseline configs in staged manifest')
    individual={}
    for c in CHARTS:
        entry=man['charts'][c]
        for typ,k,h in [('config','source_config','source_config_sha256'),('dataset','source_dataset','source_dataset_sha256')]:
            src=Path(entry[k]);dest=f'original_training_inputs/{typ}s/{c}{src.suffix}'
            if not src.is_file() or sha(src)!=entry[h]:raise RuntimeError('Historical source changed '+str(src))
            individual[dest]=src
    return dirs,individual

def walk_files(p):
    # Link avoidance is deliberate: a frozen copy must not depend on mutable external targets.
    for here, subdirs, files in os.walk(p,followlinks=False):
        for name in subdirs+files:
            item=Path(here)/name
            if item.is_symlink():raise RuntimeError('Source symlink would invalidate self-contained freeze: '+str(item))
        for name in files:
            item=Path(here)/name
            if item.is_file():yield item

def stats_dirs(dirs,individual):
    size=0;count=0;report={}
    for name,path in dirs.items():
        if not path.is_dir():raise RuntimeError('Missing baseline source directory: '+str(path))
        files=list(walk_files(path))
        total=sum(f.stat().st_size for f in files)
        report[name]={'files':len(files),'bytes':total,'path':str(path)}
        count+=len(files);size+=total
    for name,p in individual.items():
        count+=1;size+=p.stat().st_size
    return count,size,report

def scientific_check(args):
    root=args.root
    data=root/'atlas_n76_fullc_refresh_v2/payload'
    audit=root/'atlas_n76_baseline_modal_audit_v1/results'
    s=root/'atlas_n76_ref2000_spectral_audit_v1/results/00_SUMMARY.json'
    a=readj(audit/'00_SUMMARY.json')
    b=readj(s)
    if a['chart_uses']!=152 or a['unique_anchors']!=76 or len(a['per_chart'])!=12:
        raise RuntimeError('Modal baseline audit incomplete (152/76/12 expected)')
    if b['reference_points']!=2000 or b['training_coordinate_exclusions']!=11 or b['unique_nontraining_covered_points']!=1794:
        raise RuntimeError('Historical spectral REF2000 audit differs from observed baseline')
    if b['uncovered_nontraining_target_ids'] is None or len(b['uncovered_nontraining_target_ids'])!=195:
        raise RuntimeError('Spectral audit coverage mismatch')
    for c in CHARTS:
        run=data/'runs'/c
        for filename in ('final_checkpoint.pt','initial_checkpoint.pt','best_joint_checkpoint.pt',
                         'resolved_config.json','spectral_metrics.json','training_history.csv',
                         'spectral_audit_predictions.csv','checkpoint_selection.json'):
            if not (run/filename).is_file():raise RuntimeError('Missing '+str(run/filename))
        if not (audit/c/'SUMMARY.json').is_file():raise RuntimeError('Missing modal chart '+c)
        conf=readj(run/'resolved_config.json')
        if conf.get('use_modal_supervision') is not False or int(conf.get('n_modal_anchors',-1))!=0:
            raise RuntimeError('This is not the original spectral-only direct supervision baseline: '+c)
    modal_idx=root/'atlas_n76_fullc_refresh_v2/payload/MODAL_REFERENCE_INDEX_76.csv'
    with modal_idx.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    if len(rows)!=76:raise RuntimeError('Expected 76 modal NPZ SHA references')
    for row in rows:
        if sha(row['mode_npz'])!=row['mode_npz_sha256'] or sha(row['source_result'])!=row['source_result_sha256']:
            raise RuntimeError('NPZ/RESULT changed: '+row['anchor_id'])
    man=readj(data/'MANIFEST.json')
    trainer=args.repo/'scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'
    if sha(trainer)!=man['source_sha256']['trainer']:
        raise RuntimeError('Trainer version does not match actual training manifest')
    print('[SCIENTIFIC PREFLIGHT OK] 12 checkpoints, 76 nominal modes, 152 uses, 2000 REF2000 references; test still sealed',flush=True)
    return man

def signature(base):
    result={}
    for p in sorted(walk_files(base)):
        rel=p.relative_to(base).as_posix()
        result[rel]={'sha256':sha(p),'bytes':p.stat().st_size}
    return result

def verify(archive):
    ok=readj(archive/'FROZEN_OK.json')
    expected=readj(archive/'FILE_MANIFEST.json')
    actual=signature(archive)
    for special in ('FILE_MANIFEST.json','FROZEN_OK.json'):
        actual.pop(special,None)
    if expected!=actual:
        missing=sorted(set(expected)-set(actual))[:10]
        added=sorted(set(actual)-set(expected))[:10]
        changed=sorted(k for k in set(expected)&set(actual) if expected[k]!=actual[k])[:10]
        raise RuntimeError(f'Archive integrity mismatch. Missing={missing}, added={added}, changed={changed}')
    if len(expected)!=ok['n_files'] or sum(x['bytes'] for x in expected.values())!=ok['n_bytes']:
        raise RuntimeError('Frozen manifest total mismatch')
    print('[VERIFIED] baseline files:',len(expected),'total bytes:',ok['n_bytes'],'all SHA256 match',flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--kit',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    gr=ap.add_mutually_exclusive_group(required=True)
    gr.add_argument('--preflight',action='store_true')
    gr.add_argument('--freeze',action='store_true')
    gr.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    for n in ('root','repo','kit','out'):setattr(args,n,getattr(args,n).expanduser().resolve())
    if args.verify:return verify(args.out)
    if args.out.exists():raise RuntimeError('Freeze destination already exists. No overwrite: '+str(args.out))
    if args.out==args.root or args.out==args.repo or args.out==args.kit:
        raise RuntimeError('Freeze cannot overwrite its sources')
    if any(args.out==p or p in args.out.parents for p in (args.kit,args.repo)):
        raise RuntimeError('Freeze output cannot be inside copied toolkit or repo code')
    if not args.root.is_dir() or not args.repo.is_dir() or not args.kit.is_dir():raise RuntimeError('Source directory absent')
    man=scientific_check(args)
    dirs,files=sources(args)
    if any(args.out==p or p in args.out.parents for p in dirs.values()):
        raise RuntimeError('Output is nested inside a copied source directory')
    n,size,report=stats_dirs(dirs,files)
    print('[ESTIMATE]',n,'files; size GiB=',round(size/1024**3,3),flush=True)
    for name,item in report.items():print(' ',name,item['files'],'files',round(item['bytes']/1024**2,2),'MiB',flush=True)
    print('[SOURCE] Historical configs/datasets:',len(files),'extra files',flush=True)
    if args.preflight:
        print('[READY] read-only preflight; source folders unchanged; destination not created',flush=True)
        return
    args.out.parent.mkdir(parents=True,exist_ok=True)
    usage=shutil.disk_usage(args.out.parent)
    if usage.free < size*1.15+100*1024*1024:
        raise RuntimeError('Insufficient free filesystem bytes, including 15% reserve. Have '+str(usage.free)+' need '+str(int(size*1.15)))
    # A private staging directory avoids pretending a partially copied archive is frozen.
    stage=args.out.parent/('.baseline_stage_'+uuid.uuid4().hex[:12])
    if stage.exists():raise RuntimeError('Stage collision')
    stage.mkdir()
    try:
        for name,p in dirs.items():
            dest=stage/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            print('[COPY]',name,flush=True)
            shutil.copytree(p,dest,symlinks=False,copy_function=shutil.copy2)
        for name,p in files.items():
            dest=stage/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dest)
        print('[HASH] Verifying original and frozen source SHA256',flush=True)
        hashes={}
        for name,p in dirs.items():
            for f in walk_files(p):
                rel=f.relative_to(p)
                target=stage/name/rel
                if sha(f)!=sha(target):raise RuntimeError('Copy checksum mismatch '+str(f))
                hashes[(Path(name)/rel).as_posix()]={'sha256':sha(target),'bytes':target.stat().st_size}
        for name,p in files.items():
            f=stage/name
            if sha(p)!=sha(f):raise RuntimeError('Historical input copy mismatch '+name)
            hashes[name]={'sha256':sha(f),'bytes':f.stat().st_size}
        research={
            'title':'KH supersonic N76 fullc atlas baseline (immutable snapshot)',
            'classification':'SPECTRAL_REFERENCE_SUPERVISION_ONLY_PLUS_MODAL_PHYSICS; NOT DIRECT MODAL ANCHOR SUPERVISION',
            'reference_point_count':2000,'atlas_chart_count':12,'distinct_spectral_training_anchors':76,
            'chart_anchor_uses':152,'modal_reference_npz_count':76,
            'modal_audit_reference_status':'IN_SAMPLE_ON_76_TRAINED_SPECTRAL_COORDINATES; NOT AN INDEPENDENT MODAL TEST',
            'ref2000_spectral_audit_status':'EXTERNAL_DIAGNOSTIC; NOT SEALED INDEPENDENT TEST',
            'historical_test_status':'SEALED - DO NOT OPEN',
            'anchor6_status':'NOMINAL_AND_STRICT_PASS; COARSE_MATCH_1.006e-6_SLIGHTLY_OVER_1e-6',
            'branch_limitation':'REF2000 global branch certification not asserted; ID69 Blumen discrepancy flagged',
            'original_training_config_sha256':man['source_sha256']['trainer'],
            'immutable_src_paths':{k:str(v) for k,v in dirs.items()},
            'baseline_goal':'Measure delta in spectral and modal metrics for otherwise identical baseline_plus_modale',
        }
        (stage/'SCIENTIFIC_SCOPE.json').write_text(json.dumps(research,indent=2,ensure_ascii=False)+'\n')
        hashes['SCIENTIFIC_SCOPE.json']={'sha256':sha(stage/'SCIENTIFIC_SCOPE.json'),'bytes':(stage/'SCIENTIFIC_SCOPE.json').stat().st_size}
        # SHA256SUMS enumerates every payload file except itself and the final manifests.
        with (stage/'SHA256SUMS.txt').open('x') as f:
            for path,v in sorted(hashes.items()):f.write(v['sha256']+'  '+path+'\n')
        hashes['SHA256SUMS.txt']={'sha256':sha(stage/'SHA256SUMS.txt'),'bytes':(stage/'SHA256SUMS.txt').stat().st_size}
        (stage/'FILE_MANIFEST.json').write_text(json.dumps(hashes,indent=2,sort_keys=True)+'\n')
        receipt={'freeze_version':'KH_SUP_BASELINE_N76_FREEZE_V1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                 'n_files':len(hashes),'n_bytes':sum(v['bytes'] for v in hashes.values()),
                 'complete':True,'source_project':str(args.root),'source_repository':str(args.repo),
                 'scope':'Contains full N76 training and modal/spectral audits, REF2000 V2/V3 and related P1/P2/P3 evidence, original chart inputs, trainer sources; excludes unrelated repo/campaigns.',
                 'caveat':'Source run checkpoints remain available; this copy is an independent archive, SHA256-checked at creation.'}
        (stage/'FROZEN_OK.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print('[VERIFY] Stage completeness',flush=True)
        verify(stage)
        for p in sorted(stage.rglob('*'),key=lambda x:len(x.parts),reverse=True):
            try:
                if p.is_file():p.chmod(p.stat().st_mode&~(stat.S_IWUSR|stat.S_IWGRP|stat.S_IWOTH))
                elif p.is_dir():p.chmod(p.stat().st_mode&~(stat.S_IWUSR|stat.S_IWGRP|stat.S_IWOTH))
            except OSError as e:raise RuntimeError('Unable to mark snapshot read-only '+str(p)) from e
        os.rename(stage,args.out)
        print('[FROZEN]',args.out,flush=True)
        print('[DONE] All baseline source files preserved, 100% checksummed, archive marked read-only',flush=True)
    except BaseException:
        print('[STOP] Freeze unsuccessful. Original source untouched. Inspect stage:',stage,flush=True)
        raise

if __name__=='__main__':main()
