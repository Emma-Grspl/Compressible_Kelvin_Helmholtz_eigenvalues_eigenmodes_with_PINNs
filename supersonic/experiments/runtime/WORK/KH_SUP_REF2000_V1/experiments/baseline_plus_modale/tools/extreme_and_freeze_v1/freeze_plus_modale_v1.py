#!/usr/bin/env python3
"""Create/verify standalone SHA256 snapshot of N76 baseline_plus_modale.

Only writes a NEW sibling experiments/baseline_plus_modale_frozen; never modifies the
live plus experiment or baseline. Copy-only, no links. Crash leaves a stage folder.
"""
from __future__ import annotations
import argparse,hashlib,os,csv,json,stat,shutil,tempfile,datetime
from pathlib import Path

CHARTS=('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def readj(p):return json.loads(Path(p).read_text())
def require(c,msg):
    if not c:raise RuntimeError(msg)
def walk_files(root):
    files=[]
    for p in root.rglob('*'):
        require(not p.is_symlink(),f'Symlink prohibited in independent archive: {p}')
        if p.is_file():files.append(p)
        elif not p.is_dir():raise RuntimeError(f'Unsupported file type: {p}')
    return sorted(files)

def preflight(base,plus,out):
    base=base.resolve();plus=plus.resolve();out=out.resolve()
    require((base/'FROZEN_OK.json').is_file() and readj(base/'FROZEN_OK.json')['complete'] is True,'Original baseline not verified frozen')
    require(plus.is_dir() and (plus/'payload/MANIFEST.json').is_file(),'Missing new experiment payload')
    require(out!=plus and plus not in out.parents and out!=base and base not in out.parents,'Archive must be a separate sibling')
    require(plus.parent==out.parent and out.name=='baseline_plus_modale_frozen','Destination must be experiments/baseline_plus_modale_frozen')
    require(not out.exists(),'Frozen destination already exists')
    required=(
     'payload/MANIFEST.json','payload/TRAINER_MODAL_ONLY_DIFF.patch',
     'payload/assets/MODAL_REFERENCE_INDEX_76.csv',
     'audits/modal_n76/00_SUMMARY.json','audits/ref2000_spectral/00_SUMMARY.json',
     'audits/comparison/AB_METRICS.json',
     'audits/spectral_extremes_v1/00_SUMMARY.json',
     'audits/spectral_extremes_v1/README_AUDIT.md',
    )
    for p in required:require((plus/p).is_file(),f'Missing required output {p}')
    for ch in CHARTS:
        run=plus/'payload/runs'/ch
        for f in ('final_checkpoint.pt','training_history.csv','resolved_config.json','spectral_metrics.json'):
            require((run/f).is_file(),f'Missing {ch}: {f}')
        with (run/'training_history.csv').open(newline='') as f:
            reader=csv.DictReader(f)
            from collections import Counter
            counts=Counter(r['stage'] for r in reader)
        require(counts=={'spectral_prefit':2000,'modal_frozen_spectrum':4000,'joint':4000},f'Unexpected training phase counts {ch}: {counts}')
    idx=plus/'audits/spectral_extremes_v1/00_SUMMARY.json';summary=readj(idx)
    require(summary.get('n_predictions')==3022 and summary.get('n_unique_covered')==1794,'Extreme audit incomplete')
    ab=readj(plus/'audits/comparison/AB_METRICS.json')
    require('modal_in_sample' in ab and 'ref2000_diagnostic' in ab,'AB comparison missing')
    modal=readj(plus/'audits/modal_n76/00_SUMMARY.json')
    spec=readj(plus/'audits/ref2000_spectral/00_SUMMARY.json')
    require(modal['chart_uses']==152 and modal['unique_anchors']==76 and len(modal['per_chart'])==12,'Modal audit incomplete')
    require(spec['reference_points']==2000 and spec['unique_nontraining_covered_points']==1794 and len(spec['uncovered_nontraining_target_ids'])==195,'Spectral REF2000 audit incomplete')
    # REF2000 and frozen baseline diagnostic must be present to make comparison independently inspectable.
    ref=base/'campaign/ref2000_branch_audit_v1/results/01_ALL_2000_NUMERIC_CANDIDATES.csv'
    comparisons={
      'frozen_baseline/FROZEN_OK.json':base/'FROZEN_OK.json',
      'frozen_baseline/modal/00_SUMMARY.json':base/'campaign/atlas_n76_baseline_modal_audit_v1/results/00_SUMMARY.json',
      'frozen_baseline/modal/01_ALL_CHART_ANCHOR_MODAL_METRICS.csv':base/'campaign/atlas_n76_baseline_modal_audit_v1/results/01_ALL_CHART_ANCHOR_MODAL_METRICS.csv',
      'frozen_baseline/spectral/00_SUMMARY.json':base/'campaign/atlas_n76_ref2000_spectral_audit_v1/results/00_SUMMARY.json',
      'frozen_baseline/spectral/01_PER_CHART_NONANCHOR_PREDICTIONS.csv':base/'campaign/atlas_n76_ref2000_spectral_audit_v1/results/01_PER_CHART_NONANCHOR_PREDICTIONS.csv',
      'frozen_baseline/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv':ref,
    }
    for key,path in comparisons.items():require(path.is_file(),f'Missing frozen baseline comparison source: {path}')
    sourcefiles=walk_files(plus)
    size=sum(p.stat().st_size for p in sourcefiles)+sum(p.stat().st_size for p in comparisons.values())
    print('[SCIENTIFIC PREFLIGHT OK] 12 full runs, 152 modal uses, REF2000 3022 predictions, A/B and extreme error audit',flush=True)
    print(f'[ESTIMATE] {len(sourcefiles)} experiment files + {len(comparisons)} frozen comparison sources, {size/2**20:.2f} MiB',flush=True)
    print('[PRESERVE] Original baseline and live plus experiment remain unchanged',flush=True)
    return sourcefiles,comparisons

def freeze(base,plus,out):
    src,comps=preflight(base,plus,out)
    # Ensure source work tree is not part of output by construction.
    stage=Path(tempfile.mkdtemp(prefix='.baseline_plus_modale_frozen_stage_',dir=out.parent))
    manifest=[]
    try:
        entries=[(p,'experiment/'+str(p.relative_to(plus))) for p in src]
        entries += [(p,k) for k,p in sorted(comps.items())]
        for i,(source,rel) in enumerate(entries,1):
            dest=stage/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            expected=sha(source)
            shutil.copy2(source,dest,follow_symlinks=False)
            actual=sha(dest)
            require(expected==actual,f'COPY HASH MISMATCH: {rel}')
            require(sha(source)==expected,f'Source changed during copy: {source}')
            manifest.append({'path':rel,'size_bytes':dest.stat().st_size,'sha256':expected})
            if i%500==0:print(f'[COPY VERIFIED] {i}/{len(entries)}',flush=True)
        manifest.sort(key=lambda e:e['path'])
        results={'version':'KH_SUP_BASELINE_PLUS_MODALE_FROZEN_V1',
            'scientific_scope':'N76 FULLC 12 experts: spectral+modal supervision and complete audit including extreme spectral errors',
            'origin_plus':str(plus),'origin_baseline':str(base),
            'baseline_freeze_sha256':sha(base/'FROZEN_OK.json'),
            'n_files':len(manifest),'n_bytes':sum(x['size_bytes'] for x in manifest),
            'files':manifest,
            'test_status':'Historical sealed test remains unopened',
            'reference_caveat':'REF2000 is a fixed design-informed diagnostic, not an untouched independent test',
            'path_caveat':'Original absolute paths in copied configs remain historical provenance, not automatically relocated runnable paths'}
        (stage/'FILE_MANIFEST.json').write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')
        (stage/'SHA256SUMS.txt').write_text(''.join(f"{f['sha256']}  {f['path']}\n" for f in manifest))
        marker={'freeze_version':'KH_SUP_BASELINE_PLUS_MODALE_FROZEN_V1',
            'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'complete':True,'n_files':len(manifest),'n_bytes':results['n_bytes'],
            'manifest_sha256':sha(stage/'FILE_MANIFEST.json'),
            'scope':'Separate full copy of new experiment, its code, configs, modes, checkpoints, logs and audited outputs plus minimal frozen baseline comparative inputs',
            'note':'No changes to baseline or live plus-modale experiment'}
        (stage/'FROZEN_OK.json').write_text(json.dumps(marker,indent=2,sort_keys=True)+'\n')
        validate(stage)
        for f in walk_files(stage):f.chmod(f.stat().st_mode & ~0o222)
        for d in sorted((p for p in stage.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):
            d.chmod(d.stat().st_mode & ~0o222)
        stage.chmod(stage.stat().st_mode & ~0o222)
        require(not out.exists(),'Destination raced into existence; stage retained')
        os.rename(stage,out)
        print('[FROZEN]',out,flush=True)
        print('[PASS] '+str(len(manifest))+' copied data files; 100% SHA256 verified; source trees unchanged',flush=True)
    except Exception:
        print('[INCOMPLETE] Stage retained for forensic inspection (do not erase automatically):',stage,flush=True)
        raise

def validate(out):
    require((out/'FROZEN_OK.json').is_file(),'Missing final frozen marker')
    status=readj(out/'FROZEN_OK.json')
    require(status.get('complete') is True,'Frozen state not complete')
    mani=out/'FILE_MANIFEST.json'
    require(sha(mani)==status['manifest_sha256'],'Frozen manifest hash mismatch')
    m=readj(mani);entries=m['files']
    require(len(entries)==status['n_files'] and sum(e['size_bytes'] for e in entries)==status['n_bytes'],'Frozen file counts inconsistent')
    shasums=(out/'SHA256SUMS.txt').read_text()
    require(shasums==''.join(f"{e['sha256']}  {e['path']}\n" for e in entries),'SHA256SUMS differs from manifest')
    require(len(entries)==len(set(e['path'] for e in entries)),'Duplicated paths')
    actual=walk_files(out)
    require(len(actual)==len(entries)+3,'Unexpected or missing archive files')
    for e in entries:
        rel=Path(e['path']);require(not rel.is_absolute() and '..' not in rel.parts,'Unsafe file path')
        p=out/rel
        require(p.is_file() and p.stat().st_size==e['size_bytes'] and sha(p)==e['sha256'],'SHA256 mismatch: '+str(rel))
    print(f"[VERIFIED] {len(entries)} files {status['n_bytes']} bytes; 100% SHA256 OK",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--plus',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    flags=ap.add_mutually_exclusive_group(required=True)
    flags.add_argument('--preflight',action='store_true');flags.add_argument('--freeze',action='store_true');flags.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    if args.verify:validate(args.out.resolve())
    elif args.preflight:preflight(args.baseline,args.plus,args.out)
    else:freeze(args.baseline.resolve(),args.plus.resolve(),args.out.resolve())

if __name__=='__main__':main()
