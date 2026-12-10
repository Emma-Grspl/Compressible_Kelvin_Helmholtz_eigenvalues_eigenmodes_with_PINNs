#!/usr/bin/env python3
"""Stage only refreshed eigenvalue targets for the immutable 12-chart full-c N76 atlas.

No scientific model or trainer modifications. Modes are indexed for downstream
validation, not injected into training (historical modal supervision is OFF).
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "KH_SUP_N76_FULLC_REFRESH_V2"
CHARTS = ("C00", "C01", "C02", "C10", "C11", "C12", "C20", "C21", "C22", "C30", "C31", "C32")
EXPECTED_SIZES = (10, 15, 15, 12, 17, 14, 12, 14, 9, 13, 14, 7)
HISTORICAL_TRAINER_SHA = "03a10f13c77fbdb18487eddd56a639ccfc1cf4cb919d686e67b2de4f43d216b9"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def csv_rows(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        rd = csv.DictReader(f)
        header = rd.fieldnames
        rows = list(rd)
    if not header:
        raise RuntimeError(f"Empty CSV header: {path}")
    return header, rows


def render_csv(header, rows):
    out = io.StringIO(newline='')
    wr = csv.DictWriter(out, fieldnames=header, lineterminator='\n')
    wr.writeheader()
    wr.writerows(rows)
    return out.getvalue().encode()


def key(m, a):
    return round(float(m), 9), round(float(a), 9)


def truth(v):
    return str(v).strip().lower() in ('true', '1', 'yes', 'y')


def within(parent, file):
    return file.resolve().is_relative_to(parent.resolve())


def source_checks(repo, anchors):
    tasks_path = anchors/'N76_EXACT_TASKS.json'
    prior = anchors/'N76_INPUT_MANIFEST.json'
    if not tasks_path.is_file() or not prior.is_file():
        raise RuntimeError('Missing frozen N76 exact tasks/manifest')
    tasks = read_json(tasks_path)
    source_manifest = read_json(prior)
    if len(tasks)!=76 or [int(t['index']) for t in tasks] != list(range(76)):
        raise RuntimeError('Historical N76 target IDs malformed')
    for name, digest in source_manifest['input_sha256'].items():
        f = Path(name)
        if not f.is_file() or sha(f)!=digest:
            raise RuntimeError('Frozen N76 source SHA mismatch: '+name)

    inventory = source_manifest['old_train_inventory']
    cfgs = {item['chart']: item for item in inventory.get('configs',[])}
    if set(cfgs)!=set(CHARTS):
        raise RuntimeError(f'Expected 12 fullc chart configurations: {sorted(cfgs)}')
    if inventory.get('warnings'):
        raise RuntimeError('Historical inventory warned: '+str(inventory['warnings']))
    trainers = inventory.get('trainers',[])
    if len(trainers)!=1:
        raise RuntimeError(f'Expected precisely one historical trainer, got {len(trainers)}')
    trainer = Path(trainers[0]['path']).resolve()
    if not trainer.is_file() or sha(trainer)!=trainers[0]['sha256']:
        raise RuntimeError('Historical trainer changed since N76 audit')
    if sha(trainer)!=HISTORICAL_TRAINER_SHA:
        raise RuntimeError('Trainer is NOT the historical fullc frozen SHA; refusing to change protocol')
    if not within(repo, trainer):
        raise RuntimeError('Trainer is outside intended repository')
    content = trainer.read_text()
    if content.count('modal_targets=None')<2 or content.count('include_modal=False')<2:
        raise RuntimeError('Historical modal loss behavior unexpectedly changed')
    if 'def set_seed' not in content or 'initial_checkpoint.pt' not in content:
        raise RuntimeError('Unexpected original trainer')

    by_key = {}
    for t in tasks:
        k = key(t['Mach'],t['alpha'])
        if k in by_key:
            raise RuntimeError('Duplicate global historical N76 coordinate: '+str(k))
        result_path=anchors/'results'/f"task_{int(t['index']):03d}"/'RESULT.json'
        modes_path=anchors/'results'/f"task_{int(t['index']):03d}"/'modal_arrays.npz'
        done_path=anchors/'results'/f"task_{int(t['index']):03d}"/'DONE.json'
        if not (result_path.is_file() and modes_path.is_file() and done_path.is_file()):
            raise RuntimeError('Incomplete anchor: '+str(t['index']))
        r=read_json(result_path)
        reasons=r.get('errors') or []
        i=int(t['index'])
        if i==6:
            if reasons!=['modal_coarse: modal matching']:
                raise RuntimeError('Anchor 6 unexpected errors '+str(reasons))
            if r.get('provisional_numeric_modal_pass'):
                raise RuntimeError('Anchor 6 coarse status changed unexpectedly')
            if not all(k in r.get('modal_metadata',{}) for k in ('modal_nominal','modal_strict')):
                raise RuntimeError('Anchor 6 missing nominal/strict mode')
            for label in ('modal_nominal','modal_strict'):
                meta=r['modal_metadata'][label]
                if float(meta['gamma_mismatch_at_match'])>1e-6:
                    raise RuntimeError(f'Anchor 6 {label} matching exceeds bound')
        elif not r.get('provisional_numeric_modal_pass') or reasons:
            raise RuntimeError('Non-PASS historical anchor: '+str(i))
        if r.get('branch_review_flags'):
            raise RuntimeError('Anchor carries branch warning: '+str(i))
        z=r.get('selected_spectral')
        if not z or not (math.isfinite(float(z['cr'])) and math.isfinite(float(z['ci'])) and float(z['ci'])>0):
            raise RuntimeError('Invalid eigenvalue: '+str(i))
        if key(r['Mach'],r['alpha']) != k:
            raise RuntimeError('Anchor result coordinate differs: '+str(i))
        if not (len(r.get('spectral_results',{}))==3):
            raise RuntimeError('Spectral settings missing at: '+str(i))
        by_key[k] = {'task':t,'result':r,'result_path':result_path,'modes_path':modes_path,
                     'cr':float(z['cr']),'ci':float(z['ci'])}
    return tasks, by_key, cfgs, trainer, tasks_path, prior


def resolve_dataset(repo, source):
    value=Path(source)
    path=(value if value.is_absolute() else repo/value).resolve()
    if not path.is_file() or not within(repo,path):
        raise RuntimeError(f'Original chart dataset missing/outside repo: {path}')
    return path


def prepare(repo, anchors, out):
    if out.exists():
        raise RuntimeError('Destination exists; no overwrite allowed: '+str(out))
    tasks, lookup, configs, trainer, tasks_path, prior = source_checks(repo,anchors)
    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'_stage_', dir=out.parent))
    manifest = {'version':VERSION, 'status':'PREPARED_FROM_FROZEN_HISTORICAL_N76',
        'invariant':'Only cr,ci columns in the 12 datasets and config.dataset_file change; same trainer, charts, weights, training CLI.',
        'modal_training_enabled':False,
        'mode_use':'Nominal/strict modal arrays retained solely as evaluation references',
        'anchor6_note':'Spectral+nominal/strict PASS; coarse matching review only, unrelaxed.',
        'source_paths':{'repo':str(repo),'anchors':str(anchors),'old_tasks':str(tasks_path),'old_manifest':str(prior),'trainer':str(trainer)},
        'source_sha256':{'old_tasks':sha(tasks_path),'old_manifest':sha(prior),'trainer':sha(trainer)},
        'charts':{}, 'global_unique_anchors':76}
    seen=set()
    changed_counts=Counter()
    log=[]
    index=[]
    try:
        for chart, expected_size in zip(CHARTS,EXPECTED_SIZES):
            source_cfg=Path(configs[chart]['path']).resolve()
            if not source_cfg.is_file() or sha(source_cfg)!=configs[chart]['sha256']:
                raise RuntimeError('Config changed: '+str(source_cfg))
            if 'fullc_v1' not in str(source_cfg):
                raise RuntimeError('Not a historical FULLC chart config: '+str(source_cfg))
            config=read_json(source_cfg)
            if config.get('use_spectral_supervision') is not True or config.get('use_modal_supervision') is not False or int(config.get('n_modal_anchors',-1))!=0:
                raise RuntimeError('Changed supervision flags: '+chart)
            if int(config.get('n_spectral_anchors',-1))!=expected_size:
                raise RuntimeError(f'Changed N76 anchor budget {chart}')
            source_ds=resolve_dataset(repo,config['dataset_file'])
            fields, old_rows = csv_rows(source_ds)
            if len(old_rows)!=expected_size:
                raise RuntimeError(f'{chart}: unexpected dataset size {len(old_rows)}')
            required={'Mach','alpha','cr','ci','mach_split','usable_as_training_anchor'}
            if not required.issubset(fields):
                raise RuntimeError(f'{chart}: missing columns {required-set(fields)}')
            if any(r['mach_split']!='train' or not truth(r['usable_as_training_anchor']) for r in old_rows):
                raise RuntimeError(f'{chart}: dataset eligibility differs from historic audit')
            edited=[]
            for r in old_rows:
                k=key(r['Mach'],r['alpha'])
                if k not in lookup:
                    raise RuntimeError('Training coordinate missing in N76 reconstruction: '+str(k))
                anchor=lookup[k]
                t=anchor['task']
                if chart not in {x.strip() for x in str(t.get('charts','')).split(';')} :
                    raise RuntimeError(f'{chart}: coordinate {k} not listed for this chart in the frozen N76 master')
                if abs(float(r['cr'])-float(t['old_cr']))>1e-8 or abs(float(r['ci'])-float(t['old_ci']))>1e-8:
                    raise RuntimeError(f'{chart}: old targets differ from anchor original at {k}')
                updated=dict(r)
                updated['cr']=format(anchor['cr'],'.17g')
                updated['ci']=format(anchor['ci'],'.17g')
                if any(updated[f]!=r[f] for f in fields if f not in ('cr','ci')):
                    raise RuntimeError('Unexpected non-target change')
                edited.append(updated)
                seen.add(k)
                changed_counts[chart]+=1
                log.append({'chart':chart,'anchor_id':t['index'],'Mach':r['Mach'],'alpha':r['alpha'],
                   'old_cr':r['cr'],'old_ci':r['ci'],'new_cr':updated['cr'],'new_ci':updated['ci'],
                   'global_master_split':t['historical_mach_split'],
                   'chart_local_split':r['mach_split']})
            new_ds=tmp/'datasets'/f'{chart}_anchors.csv'
            new_ds.parent.mkdir(parents=True,exist_ok=True)
            new_ds.write_bytes(render_csv(fields,edited))
            new_config=dict(config)
            new_config['dataset_file']=str((out/'datasets'/f'{chart}_anchors.csv').resolve())
            if set(new_config)!=set(config) or any(new_config[k]!=config[k] for k in config if k!='dataset_file'):
                raise RuntimeError('Non-dataset config changed in '+chart)
            new_cfg=tmp/'configs'/f'{chart}.json'
            new_cfg.parent.mkdir(parents=True,exist_ok=True)
            new_cfg.write_text(json.dumps(new_config,indent=2,ensure_ascii=False)+'\n')
            manifest['charts'][chart]={
                'source_config':str(source_cfg),'source_config_sha256':sha(source_cfg),
                'source_dataset':str(source_ds),'source_dataset_sha256':sha(source_ds),
                'new_dataset_sha256':sha(new_ds),'new_config_sha256':sha(new_cfg),
                'n_rows':len(old_rows),
                'historical_seed':config.get('seed'),
                'historical_loss_weights':config.get('loss_weights')}
        if len(seen)!=76 or sum(changed_counts.values())!=152:
            raise RuntimeError(f'Expected 76 unique / 152 chart uses; got {len(seen)} / {sum(changed_counts.values())}')
        manifest['n_chart_uses']=sum(changed_counts.values())
        manifest['train_usage_by_global_master_split']=dict(Counter(x['global_master_split'] for x in log))
        manifest['global_anchors_used_by_master_split']=dict(Counter(lookup[k]['task']['historical_mach_split'] for k in seen))
        manifest['historical_chart_local_train_only']=True
        manifest['warning']='The global master N76 train/validation/test labels differ from chart-local training labels: do not call master validation/test points held out for this atlas.'
        for k, v in sorted(lookup.items(),key=lambda kv:kv[1]['task']['index']):
            i=v['task']['index']
            index.append({'anchor_id':i,'Mach':v['task']['Mach'],'alpha':v['task']['alpha'],
                          'cr':v['cr'],'ci':v['ci'], 'global_master_split':v['task']['historical_mach_split'],
                          'mode_npz':str(v['modes_path']),'mode_npz_sha256':sha(v['modes_path']),
                          'source_result':str(v['result_path']),'source_result_sha256':sha(v['result_path']),
                          'modal_status':'COARSE_REVIEW_NOMINAL_STRICT_PASS' if i==6 else 'THREE_MODE_PASS'})
        (tmp/'MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False,sort_keys=True)+'\n')
        def write_table(file,rows):
            if not rows: return
            file.write_bytes(render_csv(list(rows[0].keys()),rows))
        write_table(tmp/'TARGET_CHANGES_152.csv',log)
        write_table(tmp/'MODAL_REFERENCE_INDEX_76.csv',index)
        tmp.rename(out)
    except BaseException:
        import shutil
        shutil.rmtree(tmp,ignore_errors=True)
        raise
    print(f'[PREPARED] {len(seen)} exact historical anchor coordinates, {sum(changed_counts.values())} chart uses, 12 FULLC charts')
    print('[TRAINER UNCHANGED]',trainer,'SHA',sha(trainer))
    print('[COARSE REVIEW] anchor 6 only; nominal/strict remain valid')
    print('[SPLITS IN MASTER]',manifest['global_anchors_used_by_master_split'])
    print('[IMPORTANT]',manifest['warning'])


def preflight(repo, anchors, out, chart_only=None):
    tasks, lookup, configs, trainer, tasks_path, prior=source_checks(repo,anchors)
    mani=read_json(out/'MANIFEST.json')
    if mani['version']!=VERSION or mani['source_sha256']['trainer']!=sha(trainer):
        raise RuntimeError('Invalid stage manifest or changed trainer')
    if mani['source_sha256']['old_tasks']!=sha(tasks_path) or mani['source_sha256']['old_manifest']!=sha(prior):
        raise RuntimeError('Changed N76 source')
    _, indexed = csv_rows(out/'MODAL_REFERENCE_INDEX_76.csv')
    if len(indexed)!=76:
        raise RuntimeError('Missing N76 modal reference index')
    for row in indexed:
        mode=Path(row['mode_npz']); result=Path(row['source_result'])
        if not mode.is_file() or sha(mode)!=row['mode_npz_sha256']:
            raise RuntimeError('Changed modal NPZ for anchor '+row['anchor_id'])
        if not result.is_file() or sha(result)!=row['source_result_sha256']:
            raise RuntimeError('Changed spectral+modal RESULT for anchor '+row['anchor_id'])
    all_keys=set()
    targets = [chart_only] if chart_only else CHARTS
    if chart_only and chart_only not in CHARTS:
        raise RuntimeError('Unknown chart '+str(chart_only))
    for chart in targets:
        entry=mani['charts'][chart]
        src_cfg=Path(entry['source_config']);src_ds=Path(entry['source_dataset'])
        if sha(src_cfg)!=entry['source_config_sha256'] or sha(src_ds)!=entry['source_dataset_sha256']:
            raise RuntimeError('Historical config/dataset changed for '+chart)
        cfg=read_json(out/'configs'/f'{chart}.json')
        old=read_json(src_cfg)
        expected_path=(out/'datasets'/f'{chart}_anchors.csv').resolve()
        if cfg.get('dataset_file')!=str(expected_path):
            raise RuntimeError('Dataset filepath mismatch: '+chart)
        if set(cfg)!=set(old) or any(cfg[k]!=old[k] for k in old if k!='dataset_file'):
            raise RuntimeError('Other chart config parameter changed: '+chart)
        new_ds=out/'datasets'/f'{chart}_anchors.csv'
        if sha(new_ds)!=entry['new_dataset_sha256'] or sha(out/'configs'/f'{chart}.json')!=entry['new_config_sha256']:
            raise RuntimeError('Staged files SHA mismatch '+chart)
        _, old_rows=csv_rows(src_ds); _, new_rows=csv_rows(new_ds)
        if len(old_rows)!=len(new_rows): raise RuntimeError('Changed chart size '+chart)
        for a,b in zip(old_rows,new_rows):
            if any(a[k]!=b[k] for k in a if k not in ('cr','ci')):
                raise RuntimeError('Non-target changed in chart '+chart)
            k=key(a['Mach'],a['alpha'])
            if abs(float(b['cr'])-lookup[k]['cr'])>1e-14 or abs(float(b['ci'])-lookup[k]['ci'])>1e-14:
                raise RuntimeError('Staged reference mismatch '+chart+' '+str(k))
            if a['mach_split'] != b['mach_split']:
                raise RuntimeError('Changed split '+chart)
            all_keys.add(k)
        if (out/'runs'/chart).exists():
            raise RuntimeError('Training output already present; refuses checkpoint reuse/overwrite: '+str(out/'runs'/chart))
    if not chart_only and len(all_keys)!=76:
        raise RuntimeError('Historical anchor coverage changed')
    print('[PREFLIGHT OK]', chart_only if chart_only else '12 fullc charts / 76 unique / 152 uses', 'original trainer and configs verified, fresh output dirs')
    print('[MASTER SPLIT WARNING]',mani['warning'])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',required=True,type=Path)
    ap.add_argument('--anchors',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true')
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--verify-chart',choices=CHARTS)
    args=ap.parse_args()
    repo=args.repo.resolve();anchors=args.anchors.resolve();out=args.out.resolve()
    if not repo.is_dir() or not anchors.is_dir(): raise RuntimeError('Invalid repo/anchor paths')
    if args.prepare: prepare(repo,anchors,out)
    else: preflight(repo,anchors,out,chart_only=args.verify_chart)

if __name__=='__main__':
    main()
