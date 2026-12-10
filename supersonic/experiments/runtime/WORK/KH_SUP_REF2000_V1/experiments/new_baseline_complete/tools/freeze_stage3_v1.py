#!/usr/bin/env python3
"""Independent SHA256 snapshot of stage3 new_baseline_complete.

Never mutates source or frozen B. Requires 14 trained checkpoint runs, N85
complete, fixed REF2000 coverage, and explicit numeric caveats.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

CHARTS = ('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32','C40','C41')

def require(condition, msg):
    if not condition:
        raise RuntimeError('[STOP] ' + msg)

def readj(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def walk(root):
    files = []
    for p in root.rglob('*'):
        require(not p.is_symlink(), f'Symlink not allowed: {p}')
        if p.is_file():
            files.append(p)
        else:
            require(p.is_dir(), f'Unsupported filesystem item: {p}')
    return sorted(files)

def check_training(src, chart):
    run = src/'payload/runs'/chart
    for rel in ('final_checkpoint.pt', 'training_history.csv', 'spectral_metrics.json'):
        require((run/rel).is_file(), f'Incomplete run {chart}: {rel}')
    with (run/'training_history.csv').open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        require('stage' in (reader.fieldnames or []), f'Missing stage in {chart}')
        require('direct_modal_supervision' in (reader.fieldnames or []), f'Missing direct modal column in {chart}')
        counts = Counter()
        for row in reader:
            counts[row['stage']] += 1
            if row['stage'] in ('modal_frozen_spectrum','joint'):
                import math
                try:
                    val = float(row['direct_modal_supervision'])
                except (TypeError, ValueError):
                    raise RuntimeError(f'Invalid modal loss {chart} / {row["stage"]}')
                require(math.isfinite(val), f'Nonfinite modal loss: {chart}')
    require(counts == {'spectral_prefit':2000,'modal_frozen_spectrum':4000,'joint':4000}, f'Unexpected 10k stages for {chart}: {counts}')

def preflight(src, b_frozen, out):
    src = src.resolve(); b_frozen = b_frozen.resolve(); out = out.resolve()
    require(src.is_dir(), f'Stage3 folder not found: {src}')
    require((b_frozen/'FROZEN_OK.json').is_file(), 'Frozen B marker absent')
    require(readj(b_frozen/'FROZEN_OK.json').get('complete') is True, 'Frozen B incomplete')
    require(src.parent == out.parent and src.name == 'new_baseline_complete' and out.name == 'new_baseline_complete_frozen', 'Destination must be sibling experiments/new_baseline_complete_frozen')
    require(out != src and src not in out.parents and out != b_frozen and b_frozen not in out.parents, 'Unsafe archive destination')
    require(not out.exists(), 'Frozen stage3 destination already exists (no overwrite)')
    info = readj(src/'payload/STAGE3_INPUT_MANIFEST.json')
    require(info['frozen_B_sha256'] == sha(b_frozen/'FROZEN_OK.json'), 'Frozen B fingerprint changed')
    require(info['unique_label_budget'] == 85, 'Unexpected anchor budget')
    index_path = src/'payload/assets/MODAL_REFERENCE_INDEX_85.csv'
    require(index_path.is_file(), 'N85 modal index missing')
    with index_path.open(newline='', encoding='utf-8-sig') as f:
        anchors = list(csv.DictReader(f))
    require(len(anchors) == 85 and len({(round(float(r['Mach']),9),round(float(r['alpha']),9)) for r in anchors}) == 85, 'N85 index duplicates or missing anchors')
    classical = readj(src/'classical_new9_v1/02_NUMERICAL_REPORT.json')
    require(classical.get('all_9_numerically_ready') is True, 'Nine classical anchors not numerically ready')
    require(classical.get('counts',{}).get('MISSING') == 0 and classical.get('counts',{}).get('REVIEW') == 0, 'Classical anchors require review')
    geometry = readj(src/'geometry_v1/00_GEOMETRY_PLAN.json')
    require(geometry.get('covered_ref2000')==2000 and geometry.get('new_uncovered')==0, 'Geometry plan incomplete')
    audit = readj(src/'audits/ref2000_coverage14_v1/00_SUMMARY.json')
    for key,value in [('n_charts',14),('n_unique_training_anchors',85),('geometric_coverage',2000),('nontraining_ref2000_total',1989),('nontraining_ref2000_covered',1989)]:
        require(audit.get(key) == value, f'Coverage audit {key} = {audit.get(key)}, expected {value}')
    require(audit.get('uncovered_nontraining_ids') == [], 'REF2000 nontraining positions still uncovered')
    require(audit.get('original_12_checkpoint_SHA256_preserved') is True, 'Old checkpoint audit flag missing')
    for chart in CHARTS:
        cp=src/'payload/runs'/chart/'final_checkpoint.pt'
        require(cp.is_file(),f'Checkpoint missing {chart}')
        if chart in info['original_chart_runs']:
            require(sha(cp)==info['original_chart_runs'][chart],f'Historical checkpoint altered: {chart}')
        else:
            require(chart in ('C40','C41'),f'Unknown chart: {chart}')
            check_training(src,chart)
    for path in ('audits/ref2000_coverage14_v1/01_ALL_14_CHART_PREDICTIONS.csv','audits/ref2000_coverage14_v1/02_OVERLAP_SEAMS.csv','payload/code/scripts/pinn_supersonic/modal_n76_supervision_v1.py'):
        require((src/path).is_file(),f'Missing source: {path}')
    ref = b_frozen/'frozen_baseline/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv'
    require(ref.is_file(), 'Original REF2000 reference missing from frozen B')
    require(sha(ref)==audit['reference_sha256'], 'REF2000 reference SHA256 mismatch')
    sources = walk(src)
    others = {
       'upstream_frozen_B/FROZEN_OK.json':b_frozen/'FROZEN_OK.json',
       'upstream_frozen_B/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv':ref,
    }
    size=sum(p.stat().st_size for p in sources)+sum(p.stat().st_size for p in others.values())
    print('[STAGE3 SCIENTIFIC PREFLIGHT PASS] 14 checkpoints, 85 modal+spectral anchors, REF2000 2000/2000',flush=True)
    print('[PROVENANCE PASS] Old 12 checkpoints, B freeze marker, original REF2000 SHA256 all match',flush=True)
    print(f'[ESTIMATE] {len(sources)} stage3 files + {len(others)} upstream fingerprints; {size / 1024**2:.2f} MiB',flush=True)
    print('[CAVEAT] Global branch certification and final modal generalization remain outside Stage 3',flush=True)
    return sources,others

def verify(out):
    out=out.resolve()
    marker=readj(out/'FROZEN_OK.json')
    require(marker.get('complete') is True, 'Missing complete freeze marker')
    manifest_file=out/'FILE_MANIFEST.json'
    require(sha(manifest_file)==marker['manifest_sha256'],'Manifest SHA mismatch')
    manifest=readj(manifest_file)
    entries=manifest['files']
    require(len(entries)==marker['n_files'],'File count mismatch')
    require(len({e['path'] for e in entries})==len(entries),'Repeated file path')
    require(sum(e['size_bytes'] for e in entries)==marker['n_bytes'],'Byte count mismatch')
    expected_sums=''.join(e['sha256']+'  '+e['path']+'\n' for e in entries)
    require((out/'SHA256SUMS.txt').read_text()==expected_sums,'SHA256SUMS manifest mismatch')
    actual=walk(out)
    require(len(actual)==len(entries)+3,'Missing or unexpected archive files')
    for e in entries:
        rel=Path(e['path'])
        require(not rel.is_absolute() and '..' not in rel.parts,'Unsafe manifest path')
        p=out/rel
        require(p.is_file() and p.stat().st_size==e['size_bytes'] and sha(p)==e['sha256'], 'Hash mismatch: '+str(rel))
    print(f'[VERIFIED] {marker["n_files"]} data files, {marker["n_bytes"]} bytes, 100% SHA256 OK',flush=True)

def freeze(src,b,out):
    sources,others=preflight(src,b,out)
    stage=Path(tempfile.mkdtemp(prefix='.new_baseline_complete_frozen_stage_',dir=out.parent))
    entries=[]
    try:
        pairs=[(p,'experiment/'+str(p.relative_to(src))) for p in sources]
        pairs += [(path,rel) for rel,path in sorted(others.items())]
        for i,(source,rel) in enumerate(pairs,1):
            dst=stage/rel
            dst.parent.mkdir(parents=True,exist_ok=True)
            source_digest=sha(source)
            shutil.copy2(source,dst,follow_symlinks=False)
            require(sha(dst)==source_digest, 'Copy corrupted: '+rel)
            require(sha(source)==source_digest, 'Source changed during freeze: '+str(source))
            entries.append({'path':rel,'size_bytes':dst.stat().st_size,'sha256':source_digest})
            if i%250==0:
                print(f'[COPY+VERIFY] {i}/{len(pairs)}',flush=True)
        entries.sort(key=lambda x:x['path'])
        manifest={'version':'KH_SUP_NEW_BASELINE_COMPLETE_FREEZE_V1',
                  'stage':'3 - geometric REF2000 coverage, not hyperparameter tuning',
                  'src_stage3':str(src),'upstream_frozen_B':str(b),
                  'upstream_frozen_B_marker_sha256':sha(b/'FROZEN_OK.json'),
                  'files':entries,
                  'caveats':['REF2000 is a fixed design-informed diagnostic, not a sealed independent test',
                    'Geometry over 2000 REF2000 coordinates is not a proof of continuous-domain coverage',
                    'Spectral maximum error thresholds are not met; tuning is Stage 4',
                    'Numerical eigenpairs do not globally certify the intended physical branch',
                    'Copied configs may retain historical absolute paths, not automatically relocatable']}
        (stage/'FILE_MANIFEST.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
        (stage/'SHA256SUMS.txt').write_text(''.join(e['sha256']+'  '+e['path']+'\n' for e in entries))
        marker={'freeze_version':'KH_SUP_NEW_BASELINE_COMPLETE_FREEZE_V1',
                'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
                'n_files':len(entries),'n_bytes':sum(e['size_bytes'] for e in entries),
                'manifest_sha256':sha(stage/'FILE_MANIFEST.json'), 'complete':True,
                'stage3_coverage':{'ref2000':2000,'nontraining':1989,'charts':14,'anchors':85},
                'no_source_mutation':True}
        (stage/'FROZEN_OK.json').write_text(json.dumps(marker,indent=2,sort_keys=True)+'\n')
        verify(stage)
        for item in walk(stage):item.chmod(item.stat().st_mode & ~0o222)
        for directory in sorted((x for x in stage.rglob('*') if x.is_dir()),key=lambda x:len(x.parts),reverse=True):
            directory.chmod(directory.stat().st_mode & ~0o222)
        stage.chmod(stage.stat().st_mode & ~0o222)
        require(not out.exists(),'Destination suddenly exists; intermediate copy preserved')
        os.rename(stage,out)
        print('[FROZEN]',out,flush=True)
        print('[PASS] Stage3 frozen read-only, sources untouched',flush=True)
    except Exception:
        print('[INCOMPLETE] Preserved partial stage for inspection:',stage,flush=True)
        raise

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage3',type=Path,required=True)
    ap.add_argument('--frozen-b',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--freeze',action='store_true')
    group.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    if args.verify:verify(args.out)
    elif args.preflight:preflight(args.stage3,args.frozen_b,args.out)
    else:freeze(args.stage3.resolve(),args.frozen_b.resolve(),args.out.resolve())

if __name__=='__main__':main()
